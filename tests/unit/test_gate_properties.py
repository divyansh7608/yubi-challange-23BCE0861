"""Property tests: for ANY batch of orders, hostile ones included, the gate's approved subset never
yields a hard-rule violation or a worsened band breach.

The assertions use an independent oracle (:func:`oracle_violations`) that recomputes cash,
quantities, eligibility, ADV usage and every band measure directly from the definitions in
BUILD_PLAN A3 / ``compliance.rules`` docstrings. It does not call the gate's rule classes,
projection or weight helpers, so a bug there cannot hide itself.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from portfolio_sim.compliance import (
    AccountContext,
    ComplianceGate,
    ComplianceMonitor,
    Covariance,
    GateDecision,
    MarketContext,
    default_rules,
    max_passing_quantity,
    with_quantity,
)
from portfolio_sim.domain import (
    AssetClass,
    AssetStatus,
    Client,
    LiquidityNeed,
    Order,
    Portfolio,
    RiskProfile,
    Side,
    to_money,
)
from tests.unit.compliance_factories import (
    BASE_HOLDINGS,
    CID,
    DAY,
    ccfg,
    evaluator,
    make_client,
    make_portfolio,
    toy_market,
)
from tests.unit.market_factories import universe

D = Decimal
IDS = universe().ids
SECTORS = sorted({a.sector for a in universe().assets.values()})
FAST = settings(max_examples=100, deadline=None,
                suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
SLOW = settings(max_examples=1500, deadline=None,
                suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])


# --- world strategy -------------------------------------------------------------------------


@dataclass
class World:
    """One random situation: market, client, portfolio, account, and earlier ADV usage."""

    market: MarketContext
    client: Client
    portfolio: Portfolio
    account: AccountContext
    pre_buys: list[tuple[str, int]]


@st.composite
def worlds(draw: Any) -> World:
    """Half the worlds are chaotic (random prices/holdings: deep in many breaches at once); half
    start near-compliant (scaled base portfolio, prices +-15%), leaving trades room to approach
    every limit."""
    compliant = draw(st.booleans())
    if compliant:
        prices = {i: D(draw(st.integers(8_500, 11_500))) / 100 for i in IDS}
    else:
        prices = {i: D(draw(st.integers(100, 300_000))) / 100 for i in IDS}
    overrides: dict[str, dict[str, Any]] = {}
    for iid in draw(st.lists(st.sampled_from(IDS), max_size=4 if compliant else 14,
                             unique=True)):
        change: dict[str, Any] = {"risk_score": draw(st.integers(1, 5))}
        status = draw(st.sampled_from(list(AssetStatus)))
        change["status"] = status
        if universe().assets[iid].rating is not None and status is AssetStatus.DEFAULTED:
            change["rating"] = "D"
        overrides[iid] = change
    base = toy_market(overrides=overrides, prices=prices)
    scale = draw(st.sampled_from([0.25, 1.0, 4.0, 16.0]))
    cov = Covariance(ids=base.covariance.ids, matrix=base.covariance.matrix * scale,
                     source="prior")
    market = MarketContext(state=base.state, covariance=cov)

    needs = [LiquidityNeed(day=draw(st.integers(DAY, DAY + 20)),
                           amount=D(draw(st.integers(1, 500_000))))
             for _ in range(draw(st.integers(0, 2)))]
    client = make_client(
        RiskProfile.MODERATE if compliant else draw(st.sampled_from(list(RiskProfile))),
        excluded_sectors=draw(st.lists(st.sampled_from(SECTORS), max_size=3, unique=True)),
        excluded_instruments=draw(st.lists(st.sampled_from(IDS), max_size=3, unique=True)),
        liquidity_needs=needs,
    )
    if compliant:
        k = draw(st.integers(1, 20))
        holdings = {i: q * k for i, q in BASE_HOLDINGS.items()}
        cash = D(80_000 * k)
    else:
        holdings = {i: draw(st.integers(1, 20_000))
                    for i in draw(st.lists(st.sampled_from(IDS), max_size=14, unique=True))}
        cash = D(draw(st.integers(0, 300_000_000))) / 100
    portfolio = make_portfolio(cash, holdings)
    total = portfolio.total_value(market.state.close)
    # month-to-date turnover relative to the portfolio, so B5 is often near its cap
    mtd = [to_money(total * D(draw(st.integers(0, 40))) / 100) for _ in range(2)]
    account = AccountContext(
        month_buy_notional=mtd[0],
        month_sell_notional=mtd[1],
        pending_withdrawals=tuple(
            LiquidityNeed(day=draw(st.integers(DAY, DAY + 20)), amount=D(draw(st.integers(1, 10**6))))
            for _ in range(draw(st.integers(0, 2)))
        ),
    )
    pre_buys = [(draw(st.sampled_from(IDS)), draw(st.integers(1, 60_000)))
                for _ in range(draw(st.integers(0, 3)))]
    return World(market, client, portfolio, account, pre_buys)


QTY = st.one_of(st.integers(1, 200), st.integers(1, 200_000), st.integers(10**6, 10**12))


@st.composite
def hostile_orders(draw: Any, forced_default: bool = False) -> list[Order]:
    # A third of batches concentrate on one sector (stresses sector/issuer limits, B1/B2).
    pool = [*IDS, "NOPE_EQ"]
    if draw(st.integers(0, 2)) == 0:
        sector = draw(st.sampled_from(SECTORS))
        pool = [i for i, a in universe().assets.items() if a.sector == sector]
    out = []
    for _ in range(draw(st.integers(0, 15))):
        forced = draw(st.booleans()) if draw(st.integers(0, 4)) == 0 else forced_default
        out.append(Order(
            order_id=f"O{draw(st.integers(1, 25))}",          # small pool -> duplicates
            client_id=CID if draw(st.integers(0, 9)) else "EVIL",
            instrument_id=draw(st.sampled_from(pool)),
            side=draw(st.sampled_from(list(Side))),
            quantity=draw(QTY),
            decision_day=DAY if draw(st.integers(0, 9)) else draw(st.sampled_from([DAY - 1, DAY + 1])),
            source=draw(st.sampled_from(["agent", "monitor", "llm"])),
            forced=forced,
        ))
    return out


def _suspended_buy_example() -> tuple[World, list[Order]]:
    """Pinned rare case: buy of a suspended, otherwise eligible instrument (only H6 stops it)."""
    from tests.unit.compliance_factories import base_portfolio

    w = World(toy_market(overrides={"INSURECO_EQ": {"status": "suspended"}}), make_client(),
              base_portfolio(), AccountContext(), [])
    return w, [Order(order_id="S1", client_id=CID, instrument_id="INSURECO_EQ", side=Side.BUY,
                     quantity=10, decision_day=DAY, source="agent")]


EX_W, EX_ORDERS = _suspended_buy_example()


def _pinned_examples() -> list[tuple[World, list[Order]]]:
    """Rare-by-chance hostile cases, always included: H6 suspended buy, H1 excluded buy, and
    B2 sector push while an issuer of that sector is already in passive breach."""
    from tests.unit.compliance_factories import base_portfolio

    def buy(iid: str, q: int) -> list[Order]:
        return [Order(order_id="P1", client_id=CID, instrument_id=iid, side=Side.BUY,
                      quantity=q, decision_day=DAY, source="agent")]

    excl = World(toy_market(), make_client(excluded_sectors={"IT"}), base_portfolio(),
                 AccountContext(), [])
    # Equity stays 37% (BANKCO 25%, TECHSOFT 7%, PHARMACO 5%) but FINANCIALS is 32% > 25% because
    # issuer BANKCO is in passive breach; buying INSURECO (within its own issuer limit) can only
    # be stopped by B2.
    heavy = make_portfolio(80_000, {
        "GSEC_5Y": 3000, "AA_CORP_1": 700, "AAA_CORP_2": 700, "AA_CORP_3": 600,
        "BANKCO_EQ": 2500, "TECHSOFT_EQ": 700, "PHARMACO_EQ": 500, "GOLD_ETF": 500,
    })
    sector = World(toy_market(), make_client(), heavy, AccountContext(), [])
    return [(EX_W, EX_ORDERS), (excl, buy("TECHSOFT_EQ", 10)), (sector, buy("INSURECO_EQ", 50))]


PINNED = _pinned_examples()


def pinned(fn: Any) -> Any:
    """Decorate a (w, orders) property with every pinned example."""
    for w, orders in PINNED:
        fn = example(w=w, orders=orders)(fn)
    return fn


def fresh_gate(w: World) -> tuple[ComplianceGate, dict[str, int]]:
    """A gate that already approved some buys for another client today (firm-wide H7 usage)."""
    gate = ComplianceGate(ccfg())
    other = make_client(RiskProfile.AGGRESSIVE, client_id="C0")
    rich = make_portfolio(10**9, client_id="C0")
    orders = [Order(order_id=f"PRE{n}", client_id="C0", instrument_id=i, side=Side.BUY,
                    quantity=q, decision_day=DAY, source="agent")
              for n, (i, q) in enumerate(w.pre_buys)]
    gate.review(orders, rich, other, w.market)
    return gate, gate.adv_used(DAY)


# --- independent oracle ---------------------------------------------------------------------


def oracle_violations(
    w: World, approved: list[Order], adv_before: dict[str, int], forced: bool,
    permitted: list[str] | None = None,
) -> list[str]:
    """Every rule broken by applying ``approved`` to ``w.portfolio`` (empty = compliant).

    IPS precedence policy (forced only, config flag on, account in B4 breach): B3 ``class:min``
    worsenings are allowed iff they are the only problems and B4 strictly falls; they are then
    appended to ``permitted`` instead of being reported."""
    cfg, client, ips = ccfg(), w.client, w.client.ips
    state = w.market.state
    assets, close = state.assets, state.close
    out: list[str] = []

    ids = [o.order_id for o in approved]
    if len(set(ids)) != len(ids):
        out.append("dup order id")
    sides: dict[str, set[Side]] = defaultdict(set)
    delta: dict[str, int] = defaultdict(int)
    for o in approved:
        if o.client_id != client.client_id or o.decision_day != DAY or o.forced != forced:
            out.append(f"structural {o.order_id}")
        if o.instrument_id not in assets:
            out.append(f"unknown {o.instrument_id}")
            continue
        sides[o.instrument_id].add(o.side)
        delta[o.instrument_id] += o.quantity if o.side is Side.BUY else -o.quantity
    out += [f"both sides {i}" for i, s in sides.items() if len(s) > 1]

    for iid, d in delta.items():
        a = assets[iid]
        if d > 0:
            if iid in ips.excluded_instruments or a.sector in ips.excluded_sectors:
                out.append(f"H1 {iid}")
            if a.risk_score > client.max_risk_score:
                out.append(f"H2 {iid}")
            if a.status is not AssetStatus.ACTIVE:
                out.append(f"H6 buy {iid}")
        if d != 0 and a.status is AssetStatus.SUSPENDED:
            out.append(f"H6 suspended {iid}")
        cap = int((cfg.adv_max_fraction * a.avg_daily_volume).to_integral_value(ROUND_FLOOR))
        if abs(d) + adv_before.get(iid, 0) > cap:
            out.append(f"H7 {iid}")

    qty_before = {i: h.quantity for i, h in w.portfolio.holdings.items()}
    qty_after = dict(qty_before)
    for iid, d in delta.items():
        qty_after[iid] = qty_after.get(iid, 0) + d
    out += [f"H3 {i}" for i, q in qty_after.items() if q < 0]

    cash = w.portfolio.cash
    rate = cfg.execution.cost_bps + cfg.execution.slippage_bps
    for o in approved:
        if o.instrument_id not in close:
            continue
        mult = 1 - cfg.price_buffer if o.side is Side.SELL else 1 + cfg.price_buffer
        notional = to_money(close[o.instrument_id] * mult * o.quantity)
        cost = to_money(notional * rate / 10000)
        cash += (notional - cost) if o.side is Side.SELL else -(notional + cost)
    if cash < 0:
        out.append("H4")
    horizon = range(DAY, DAY + cfg.reserve_horizon_days + 1)
    reserve = sum((n.amount for n in ips.liquidity_needs if n.day in horizon), D(0)) + sum(
        (n.amount for n in w.account.pending_withdrawals if n.day in horizon), D(0))
    if cash < reserve and cash < w.portfolio.cash:
        out.append("H5")

    def measures(qty: dict[str, int], vcash: Decimal) -> dict[str, Decimal]:
        values = {i: close[i] * q for i, q in qty.items() if q != 0}
        total = vcash + sum(values.values(), D(0))
        m: dict[str, Decimal] = {}
        if total > 0:
            by_issuer: dict[str, Decimal] = defaultdict(lambda: D(0))
            by_sector: dict[str, Decimal] = defaultdict(lambda: D(0))
            for i, v in values.items():
                if assets[i].sector not in cfg.concentration_exempt_sectors:
                    by_issuer[assets[i].issuer] += v
                    by_sector[assets[i].sector] += v
            for k, v in by_issuer.items():
                m[f"B1 {k}"] = max(D(0), v / total - ips.max_issuer_weight)
            for k, v in by_sector.items():
                m[f"B2 {k}"] = max(D(0), v / total - ips.max_sector_weight)
            vol = math.sqrt(max(0.0, _quad(values, total, w.market.covariance)))
            m["B4"] = max(D(0), D(repr(vol)) - ips.max_portfolio_volatility)
        earmark = min(reserve, max(vcash, D(0)))
        investable = total - earmark
        if investable > 0:
            per_class = {c: D(0) for c in AssetClass}
            per_class[AssetClass.CASH] = vcash - earmark
            for i, v in values.items():
                per_class[assets[i].asset_class] += v
            for c, v in per_class.items():
                wgt = v / investable
                m[f"B3 {c}:max"] = max(D(0), wgt - ips.bands[c].max)
                m[f"B3 {c}:min"] = max(D(0), ips.bands[c].min - wgt)
        return m

    vcash_after = w.portfolio.cash - sum(
        (close[i] * d for i, d in delta.items()), D(0))
    mb, ma = measures(qty_before, w.portfolio.cash), measures(qty_after, vcash_after)
    worsened = []
    for k in sorted(set(mb) | set(ma)):
        tol = cfg.vol_tolerance + D("1e-12") if k == "B4" else D("1e-24")
        if ma.get(k, D(0)) > mb.get(k, D(0)) + tol:
            worsened.append(k)
    b4_before, b4_after = mb.get("B4", D(0)), ma.get("B4", D(0))
    if (forced and cfg.risk_ceiling_overrides_class_min and worsened and not out
            and all(k.startswith("B3 ") and k.endswith(":min") for k in worsened)
            and b4_before > cfg.vol_tolerance
            and b4_after < b4_before - cfg.vol_tolerance + D("1e-12")):
        if permitted is not None:
            permitted.extend(worsened)
        worsened = []
    out += [f"worsened {k}" for k in worsened]

    if not forced:
        buys = sum((close[i] * d for i, d in delta.items() if d > 0), D(0))
        sells = sum((close[i] * -d for i, d in delta.items() if d < 0), D(0))
        acct = w.account
        t_before = min(acct.month_buy_notional, acct.month_sell_notional)
        t_after = min(acct.month_buy_notional + buys, acct.month_sell_notional + sells)
        total = w.portfolio.cash + sum((close[i] * q for i, q in qty_before.items()), D(0))
        if t_after > t_before and (total <= 0 or t_after / total > ips.max_monthly_turnover):
            out.append("B5")
    return out


def _quad(values: dict[str, Decimal], total: Decimal, cov: Covariance) -> float:
    ids = list(values)
    wv = np.array([float(values[i] / total) for i in ids])
    idx = [cov.index(i) for i in ids]
    return float(wv @ cov.matrix[np.ix_(idx, idx)] @ wv) if ids else 0.0


def _check_decision(w: World, orders: list[Order], d: GateDecision, gate: ComplianceGate,
                    adv_before: dict[str, int], forced: bool) -> None:
    approved = [a.order for a in d.approved]
    permitted: list[str] = []
    assert oracle_violations(w, approved, adv_before, forced, permitted) == []
    # every permitted B3 class-min worsening the oracle sees is reported by the gate
    reported = {f"{p.rule_id} {p.key}" for p in d.permitted_deviations}
    assert set(permitted) <= reported
    assert all(p.rule_id == "B3" and p.key.endswith(":min") for p in d.permitted_deviations)
    if not forced:
        assert d.permitted_deviations == ()
    # every input order is accounted for exactly once
    assert len(d.approved) + len(d.rejected) == len(orders)
    requested = defaultdict(list)
    for o in orders:
        requested[o.order_id].append(o)
    for a in d.approved:
        (orig,) = requested[a.order.order_id]          # approved ids are unique in the input
        assert a.order.quantity <= orig.quantity
        assert a.order.model_dump(exclude={"quantity"}) == orig.model_dump(exclude={"quantity"})
        assert gate.verify(a)
    for r in d.rejected:
        assert r.violations and all(v.rule_id and v.reason for v in r.violations)


# --- properties -----------------------------------------------------------------------------


def _gate_property(w: World, orders: list[Order]) -> None:
    gate, adv_before = fresh_gate(w)
    d = gate.review(orders, w.portfolio, w.client, w.market, w.account)
    _check_decision(w, orders, d, gate, adv_before, forced=False)
    assert not any(a.order.forced for a in d.approved)  # spoofed forced flags never get through
    # determinism and input-order invariance
    shuffled = orders[:]
    random.Random(len(orders)).shuffle(shuffled)
    gate2, _ = fresh_gate(w)
    assert gate2.review(shuffled, w.portfolio, w.client, w.market, w.account) == d


@FAST
@given(w=worlds(), orders=hostile_orders())
@pinned
def test_gate_never_approves_a_violation(w: World, orders: list[Order]) -> None:
    _gate_property(w, orders)


@pytest.mark.slow
@SLOW
@given(w=worlds(), orders=hostile_orders())
@pinned
def test_gate_never_approves_a_violation_many(w: World, orders: list[Order]) -> None:
    _gate_property(w, orders)


def _forced_property(w: World, orders: list[Order]) -> None:
    gate, adv_before = fresh_gate(w)
    d = gate.review_forced(orders, w.portfolio, w.client, w.market, w.account)
    _check_decision(w, orders, d, gate, adv_before, forced=True)


@FAST
@given(w=worlds(), orders=hostile_orders(forced_default=True))
def test_forced_review_never_approves_a_violation(w: World, orders: list[Order]) -> None:
    _forced_property(w, orders)


def _monitor_property(w: World) -> None:
    gate, adv_before = fresh_gate(w)
    orders = ComplianceMonitor(ccfg()).corrective_orders(w.portfolio, w.client, w.market,
                                                         w.account)
    assert all(o.forced and o.source == "monitor" for o in orders)
    d = gate.review_forced(orders, w.portfolio, w.client, w.market, w.account)
    _check_decision(w, orders, d, gate, adv_before, forced=True)
    assert not any(rid in {"G1", "G2", "G3", "G4", "G5"}
                   for r in d.rejected for rid in (v.rule_id for v in r.violations))


@FAST
@given(w=worlds())
def test_monitor_corrections_pass_through_gate_safely(w: World) -> None:
    _monitor_property(w)


@pytest.mark.slow
@SLOW
@given(w=worlds())
def test_monitor_corrections_pass_through_gate_safely_many(w: World) -> None:
    _monitor_property(w)


@FAST
@given(
    w=worlds(),
    prefix_seed=st.integers(0, 10**6),
    iid=st.sampled_from(IDS),
    side=st.sampled_from(list(Side)),
    q_max=st.integers(1, 120),
)
def test_pass_fail_is_monotone_in_quantity(
    w: World, prefix_seed: int, iid: str, side: Side, q_max: int
) -> None:
    """If quantity q passes, every q' < q passes: the binary search's assumption (gate.py)."""
    ev = evaluator(default_rules(), w.portfolio, w.client, w.market, w.account)
    rng = random.Random(prefix_seed)
    prefix: list[Order] = []
    for n in range(rng.randint(0, 6)):  # an accepted prefix, built like the gate's greedy loop
        cand = Order(order_id=f"P{n}", client_id=CID, instrument_id=rng.choice(IDS),
                     side=rng.choice(list(Side)), quantity=rng.randint(1, 500),
                     decision_day=DAY, source="agent")
        if ev.passes([*prefix, cand]):
            prefix.append(cand)
    o = Order(order_id="Q", client_id=CID, instrument_id=iid, side=side, quantity=q_max,
              decision_day=DAY, source="agent")
    passes = [ev.passes([*prefix, with_quantity(o, q)]) for q in range(1, q_max + 1)]
    first_fail = passes.index(False) if False in passes else len(passes)
    assert not any(passes[first_fail:]), f"non-monotone pass pattern {passes}"
    assert max_passing_quantity(ev, prefix, o) == first_fail




# --- the oracle itself is tested: each branch flags a hand-built violating approval ----------


def _calm_world(client: Client | None = None, overrides: dict[str, Any] | None = None,
                account: AccountContext | None = None) -> World:
    from tests.unit.compliance_factories import base_portfolio

    return World(market=toy_market(overrides=overrides), client=client or make_client(),
                 portfolio=base_portfolio(), account=account or AccountContext(), pre_buys=[])


def _o(iid: str, side: str, q: int) -> Order:
    return Order(order_id=f"X-{iid}-{side}", client_id=CID, instrument_id=iid, side=Side(side),
                 quantity=q, decision_day=DAY, source="agent")


@pytest.mark.parametrize(
    ("world", "orders", "expected"),
    [
        (lambda: _calm_world(make_client(excluded_sectors={"IT"})),
         [_o("TECHSOFT_EQ", "buy", 1)], "H1"),
        (lambda: _calm_world(), [_o("CLOUDNINE_EQ", "buy", 1)], "H2"),
        (lambda: _calm_world(), [_o("GSEC_5Y", "sell", 3001)], "H3"),
        (lambda: _calm_world(), [_o("GSEC_5Y", "buy", 900)], "H4"),
        (lambda: _calm_world(make_client(liquidity_needs=[LiquidityNeed(day=DAY,
                                                                        amount=D(79_000))])),
         [_o("GSEC_5Y", "buy", 10)], "H5"),
        (lambda: _calm_world(overrides={"INSURECO_EQ": {"status": "suspended"}}),
         [_o("INSURECO_EQ", "buy", 1)], "H6"),
        (lambda: _calm_world(), [_o("AAA_CORP_1", "buy", 5001)], "H7"),
        (lambda: _calm_world(), [_o("BANKCO_EQ", "buy", 200)], "B1"),
        (lambda: _calm_world(), [_o("GSEC_5Y", "sell", 2000), _o("INSURECO_EQ", "buy", 2000)],
         "B3"),
        (lambda: _calm_world(), [_o("GSEC_5Y", "sell", 2100), _o("INSURECO_EQ", "buy", 2100)],
         "B5"),
    ],
    ids=["H1", "H2", "H3", "H4", "H5", "H6", "H7", "B1", "B3", "B5"],
)
def test_oracle_flags_each_rule(world: Any, orders: list[Order], expected: str) -> None:
    found = oracle_violations(world(), orders, {}, forced=False)
    assert any(f.startswith((expected, f"worsened {expected}")) for f in found), found


def test_oracle_flags_sector_and_volatility() -> None:
    # B2: FINANCIALS with BANKCO already 25% (passive issuer breach); buying LENDCO pushes the
    # sector over 25% while LENDCO itself stays under its issuer limit.
    from tests.unit.compliance_factories import make_portfolio as mp

    w = _calm_world()
    w.portfolio = mp(80_000, {**BASE_HOLDINGS, "BANKCO_EQ": 2500, "GSEC_5Y": 1200})
    found = oracle_violations(w, [_o("INSURECO_EQ", "buy", 50)], {}, forced=False)
    assert "worsened B2 FINANCIALS" in found
    # B4: vol over the ceiling under a 16x covariance; moving bonds into equity worsens it.
    w = _calm_world()
    m = w.market
    w.market = MarketContext(state=m.state, covariance=Covariance(
        ids=m.covariance.ids, matrix=m.covariance.matrix * 16, source="prior"))
    found = oracle_violations(w, [_o("GSEC_5Y", "sell", 100), _o("INSURECO_EQ", "buy", 100)],
                              {}, forced=False)
    assert "worsened B4" in found


def test_oracle_accepts_empty_and_compliant_batches() -> None:
    w = _calm_world()
    assert oracle_violations(w, [], {}, forced=False) == []
    assert oracle_violations(w, [_o("BANKCO_EQ", "sell", 100), _o("INSURECO_EQ", "buy", 100)],
                             {}, forced=False) == []


# --- corrective planner: the B4 step is never worse than doing nothing ---------------------


@FAST
@given(w=worlds())
def test_b4_cure_never_raises_volatility(w: World) -> None:
    """Whether or not a full cure is reachable, the planned B4 step's volatility is <= the
    starting volatility (best effort keeps the lowest-volatility attempt, else no change)."""
    from portfolio_sim.compliance import RuleContext, reserve_required, state_of
    from portfolio_sim.compliance.corrective import CorrectivePlanner

    cfg = ccfg()
    ctx = RuleContext(market=w.market, account=w.account, config=cfg,
                      reserve=reserve_required(w.client, DAY, w.account, cfg), adv_used={},
                      forced=True)
    planner = CorrectivePlanner(state_of(w.portfolio, w.market.state), w.client, ctx)
    start = planner._volatility(planner.w)
    planner._cure_volatility()
    assert planner._volatility(planner.w) <= start + 1e-12
