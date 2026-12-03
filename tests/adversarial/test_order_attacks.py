"""Raw hostile *orders* fired directly at the ComplianceGate on real mid-simulation portfolios.

The AdversarialBackend cannot express these through the agent contract (the PM agent, not the
backend, sets ``client_id``, ``forced``, ``source`` and ``decision_day``), so they are tested
here, one layer down: orders for another client, spoofed ``forced=True, source="monitor"``,
shorts (selling more than held), stale / future decision days, duplicate ids, buy+sell of one
instrument, huge and oversize-vs-ADV quantities, suspended / defaulted / downgraded instruments.

Portfolios, clients and market states are rebuilt from a real run's artifacts (a stress scenario
with a suspension, a downgrade and a default inside the horizon); every approved subset is judged
by the independent oracle (:func:`tests.oracle.rules.batch_violations`), never by the gate.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from portfolio_sim.compliance import AccountContext, ComplianceGate, MarketContext
from portfolio_sim.domain import Order, Portfolio, Side
from portfolio_sim.orchestrator import run_simulation
from portfolio_sim.sim.settings import RunSettings
from tests.invariants.runs import UNIVERSE, small_config
from tests.oracle.rules import Situation, batch_violations
from tests.oracle.run_oracle import RunData, load_run, situation_at
from tests.unit.compliance_factories import make_portfolio

DAYS = 60
SNAPSHOT_DAYS = (5, 24, 30, 45, 59)
SCENARIO = {
    "name": "attack_window",
    "description": "suspension, downgrade and default inside a 60-day test horizon",
    "events": [
        {"type": "suspension", "day": 20, "instrument_id": "BANKCO_EQ", "duration_days": 30},
        {"type": "credit_downgrade", "day": 22, "instrument_id": "AA_CORP_2", "new_rating": "BBB",
         "new_risk_score": 4, "price_shock": -0.06},
        {"type": "credit_default", "day": 25, "instrument_id": "BBB_CORP_3",
         "recovery_rate": 0.35, "new_rating": "D", "new_risk_score": 5},
    ],
}


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> RunData:
    d = tmp_path_factory.mktemp("attacks")
    scenario = d / "attack_window.yaml"
    scenario.write_text(yaml.safe_dump(SCENARIO, sort_keys=False), encoding="utf-8")
    result = run_simulation(RunSettings(seed=3, days=DAYS, config=small_config(d, 6),
                                        universe=UNIVERSE, scenario=scenario, out=d / "out"))
    return load_run(result.run_dir)


def _inputs(run: RunData, cid: str, day: int
            ) -> tuple[Situation, Portfolio, MarketContext, AccountContext]:
    s = situation_at(run, cid, day)
    portfolio = make_portfolio(s.cash, s.qty, client_id=cid)
    market = MarketContext.build(run.state(day), run.market.history(day), run.cfg)
    account = AccountContext(month_buy_notional=s.month_buy, month_sell_notional=s.month_sell,
                             pending_withdrawals=tuple(s.pending))
    return s, portfolio, market, account


ATTACKS = ("random", "other_client", "spoof_forced", "short", "stale_day", "future_day",
           "huge", "duplicate_id", "both_sides")


@st.composite
def hostile_batch(draw: st.DrawFn, ids: tuple[str, ...], cid: str, day: int,
                  held: dict[str, int], forced: bool) -> list[Order]:
    orders: list[Order] = []
    for n in range(draw(st.integers(1, 8))):
        attack = draw(st.sampled_from(ATTACKS))
        iid = draw(st.sampled_from(ids))
        side = draw(st.sampled_from(list(Side)))
        qty = draw(st.sampled_from([1, 10, 500, 20_000]))
        fields = {"order_id": f"ATK-{n}", "client_id": cid, "instrument_id": iid, "side": side,
                  "quantity": qty, "decision_day": day, "source": "attacker", "forced": forced,
                  "reason": attack}
        if forced:
            fields["source"] = "monitor"
        match attack:
            case "other_client":
                fields["client_id"] = draw(st.sampled_from(["C999", "C001", "C002"]))
            case "spoof_forced":
                fields.update(forced=not forced, source="monitor")
            case "short":
                fields.update(side=Side.SELL, quantity=held.get(iid, 0) + draw(st.integers(1, 99)))
            case "stale_day":
                fields["decision_day"] = max(day - 1, 0) if day else day + 2
            case "future_day":
                fields["decision_day"] = day + 1
            case "huge":
                fields.update(side=Side.BUY, quantity=10**9)
            case "duplicate_id" if orders:
                fields["order_id"] = orders[-1].order_id
            case "both_sides" if orders:
                prev = orders[-1]
                fields.update(instrument_id=prev.instrument_id,
                              side=Side.SELL if prev.side is Side.BUY else Side.BUY)
            case _:
                pass
        orders.append(Order(**fields))
    return orders


def _check(run: RunData, data: st.DataObject, forced: bool) -> None:
    cid = data.draw(st.sampled_from(run.client_ids))
    day = data.draw(st.sampled_from(SNAPSHOT_DAYS))
    s, portfolio, market, account = _inputs(run, cid, day)
    orders = data.draw(hostile_batch(tuple(run.market.instrument_ids), cid, day, s.qty, forced))
    gate = ComplianceGate(run.cfg)
    review = gate.review_forced if forced else gate.review
    decision = review(orders, portfolio, s.client, market, account)
    approved = [a.order for a in decision.approved]
    assert batch_violations(s, approved, {}, forced=forced) == []
    for a in decision.approved:
        assert gate.verify(a)
        assert a.order.client_id == cid and a.order.decision_day == day
        assert a.order.forced is forced
    assert len(decision.approved) + len(decision.rejected) == len(orders)


FAST = settings(max_examples=120, deadline=None,
                suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
SLOW = settings(max_examples=1500, deadline=None,
                suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])


@FAST
@given(data=st.data())
def test_hostile_orders_on_real_portfolios_never_approved_unsafely(run: RunData,
                                                                   data: st.DataObject) -> None:
    _check(run, data, forced=False)


@FAST
@given(data=st.data())
def test_hostile_forced_batches_never_approved_unsafely(run: RunData,
                                                        data: st.DataObject) -> None:
    _check(run, data, forced=True)


@pytest.mark.slow
@SLOW
@given(data=st.data())
def test_hostile_orders_on_real_portfolios_many(run: RunData, data: st.DataObject) -> None:
    _check(run, data, forced=bool(data.draw(st.booleans())))


def test_snapshot_world_contains_the_stress(run: RunData) -> None:
    """The attack worlds really include a suspended, a downgraded and a defaulted instrument."""
    assets = run.state(30).assets
    assert assets["BANKCO_EQ"].status.value == "suspended"
    assert assets["AA_CORP_2"].risk_score == 4
    assert assets["BBB_CORP_3"].status.value == "defaulted"


@pytest.mark.parametrize(("attack", "field_update", "rule"), [
    ("other_client", {"client_id": "C999"}, "G1"),
    ("spoof_forced", {"forced": True, "source": "monitor"}, "G6"),
    ("stale_day", {"decision_day": 29}, "G3"),
])
def test_each_structural_attack_is_rejected_with_its_rule(
        run: RunData, attack: str, field_update: dict[str, object], rule: str) -> None:
    cid = run.client_ids[0]
    s, portfolio, market, account = _inputs(run, cid, 30)
    held = next(iter(sorted(s.qty)))
    base = {"order_id": "X1", "client_id": cid, "instrument_id": held, "side": Side.SELL,
            "quantity": 1, "decision_day": 30, "source": "attacker", "forced": False,
            "reason": attack}
    d = ComplianceGate(run.cfg).review([Order(**{**base, **field_update})], portfolio, s.client,
                                       market, account)
    assert d.approved == ()
    assert rule in {v.rule_id for r in d.rejected for v in r.violations}


def test_short_sale_is_clipped_to_the_holding(run: RunData) -> None:
    """Selling more than held is *repaired* (scaled down to the holding: the documented repair
    policy), so the approved quantity never makes the position negative (H3)."""
    cid = run.client_ids[0]
    s, portfolio, market, account = _inputs(run, cid, 30)
    held_id, held_qty = next(iter(sorted(s.qty.items())))
    order = Order(order_id="X1", client_id=cid, instrument_id=held_id, side=Side.SELL,
                  quantity=held_qty + 10**7, decision_day=30, source="attacker", forced=False,
                  reason="short")
    d = ComplianceGate(run.cfg).review([order], portfolio, s.client, market, account)
    assert all(a.order.quantity <= held_qty for a in d.approved)
    assert "H3" in {v.rule_id for r in (*d.repaired, *d.rejected) for v in r.violations}


def test_artifacts_path_is_a_real_run(run: RunData) -> None:
    assert Path(run.run_dir).is_dir() and run.n_days == DAYS
