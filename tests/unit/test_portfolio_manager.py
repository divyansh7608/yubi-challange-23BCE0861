"""Portfolio Manager: tilted targets within bands, drift trigger, eligible buys, safe order fields."""

from __future__ import annotations

from decimal import Decimal

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from portfolio_sim.agents import (
    MarketView,
    PortfolioManager,
    RebalanceDecision,
    is_eligible,
    neutral_view,
    orders_from_decision,
)
from portfolio_sim.backends import DecisionLog, DecisionOutcome
from portfolio_sim.backends.heuristics.portfolio_manager import class_targets
from portfolio_sim.compliance import ComplianceGate
from portfolio_sim.domain import AssetClass, Client, Portfolio, RiskProfile, Side, to_money
from tests.unit.agent_factories import StubBackend, agents_cfg, make_runner
from tests.unit.client_factories import clients_config
from tests.unit.compliance_factories import (
    BASE_HOLDINGS,
    CID,
    DAY,
    base_portfolio,
    ccfg,
    make_client,
    make_portfolio,
    real_market,
    toy_market,
)
from tests.unit.market_factories import universe

PM_CFG = agents_cfg().portfolio_manager


def _pm(primary: StubBackend | None = None, log: DecisionLog | None = None) -> PortfolioManager:
    return PortfolioManager(make_runner(primary, log=log), PM_CFG, ccfg())


def _view(day: int = DAY, **tilts: float) -> MarketView:
    return MarketView(day=day, regime="calm", confidence=1.0,
                      tilts={AssetClass(k): v for k, v in tilts.items()})


# --- class targets ------------------------------------------------------------------------------


_tilts = st.dictionaries(st.sampled_from([c for c in AssetClass if c is not AssetClass.CASH]),
                         st.floats(-1, 1, allow_nan=False))


@settings(max_examples=300, deadline=None)
@given(profile=st.sampled_from(list(RiskProfile)), tilts=_tilts,
       confidence=st.floats(0, 1, allow_nan=False),
       max_tilt=st.sampled_from(["0", "0.05", "0.2", "0.45"]),
       margin=st.sampled_from(["0", "0.01", "0.05"]))
def test_class_targets_stay_in_bands_and_sum_to_one(
    profile: RiskProfile, tilts: dict[AssetClass, float], confidence: float,
    max_tilt: str, margin: str,
) -> None:
    ips = clients_config().template(profile).ips
    cfg = PM_CFG.model_copy(update={"max_tilt": Decimal(max_tilt), "band_margin": Decimal(margin)})
    view = MarketView(day=0, regime="calm", tilts=tilts, confidence=confidence)
    t = class_targets(ips, view, cfg)
    assert sum(t.values(), Decimal(0)) == Decimal(1)
    for cls, band in ips.bands.items():
        assert band.min - Decimal("1e-20") <= t[cls] <= band.max + Decimal("1e-20"), (cls, t[cls])


def test_zero_confidence_gives_ips_targets() -> None:
    ips = clients_config().template(RiskProfile.MODERATE).ips
    t = class_targets(ips, neutral_view(0, ""), PM_CFG)
    assert t == ips.target_weights()


def test_positive_equity_tilt_raises_equity_target() -> None:
    ips = clients_config().template(RiskProfile.MODERATE).ips
    t = class_targets(ips, _view(equity=0.4), PM_CFG)  # +2%, which cash can fund
    shift = Decimal("0.4") * PM_CFG.max_tilt
    assert t[AssetClass.EQUITY] == ips.bands[AssetClass.EQUITY].target + shift
    assert t[AssetClass.CASH] == ips.bands[AssetClass.CASH].target - shift


def test_tilt_funded_by_cash_floor_is_spread_over_other_classes() -> None:
    """Aggressive cash (5%) cannot fund +5% equity (cash floor 2% + margin): the shortfall is
    taken proportionally from the other classes, so equity rises by less than max_tilt."""
    ips = clients_config().template(RiskProfile.AGGRESSIVE).ips
    t = class_targets(ips, _view(equity=1.0), PM_CFG)
    eq = ips.bands[AssetClass.EQUITY].target
    assert eq < t[AssetClass.EQUITY] < eq + PM_CFG.max_tilt
    floor = ips.bands[AssetClass.CASH].min + PM_CFG.band_margin
    assert abs(t[AssetClass.CASH] - floor) < Decimal("1e-20")  # Decimal division noise only


# --- proposals -----------------------------------------------------------------------------------


def test_holds_when_on_target() -> None:
    """BASE_HOLDINGS is exactly the moderate target allocation."""
    p = _pm().propose(make_client(), base_portfolio(), toy_market(), neutral_view(DAY, ""))
    assert p.decision.action == "hold" and p.orders == ()


def _all_cash(profile: RiskProfile, **kw: object) -> tuple[Client, Portfolio]:
    client = make_client(profile, **kw)  # type: ignore[arg-type]
    return client, make_portfolio(1_000_000)


@pytest.mark.parametrize("profile", list(RiskProfile))
def test_all_cash_account_invests_only_in_eligible_instruments(profile: RiskProfile) -> None:
    client, pf = _all_cash(profile, excluded_sectors={"TOBACCO"},
                           excluded_instruments={"GSEC_2Y"})
    market = toy_market()
    p = _pm().propose(client, pf, market, neutral_view(DAY, ""))
    assert p.decision.action == "rebalance" and p.orders
    for o in p.orders:
        assert o.side is Side.BUY
        assert is_eligible(market.state.assets[o.instrument_id], client)
        assert (o.client_id, o.decision_day, o.source, o.forced) == (CID, DAY,
                                                                     "portfolio_manager", False)
    assert len({o.order_id for o in p.orders}) == len(p.orders)


@pytest.mark.parametrize("profile", list(RiskProfile))
def test_rule_based_proposal_passes_the_real_gate_cleanly(profile: RiskProfile) -> None:
    client, pf = _all_cash(profile)
    market = toy_market()
    p = _pm().propose(client, pf, market, _view(equity=0.5, gold=-0.5))
    decision = ComplianceGate(ccfg()).review(list(p.orders), pf, client, market)
    assert decision.rejected == () and decision.repaired == ()
    assert len(decision.approved) == len(p.orders)


@pytest.mark.parametrize("day", [30, 120])
def test_proposal_passes_gate_on_simulated_market(day: int) -> None:
    market = real_market(day)
    for profile in RiskProfile:
        client, pf = _all_cash(profile)
        p = _pm().propose(client, pf, market, neutral_view(day, ""))
        decision = ComplianceGate(ccfg()).review(list(p.orders), pf, client, market)
        assert decision.rejected == () and decision.repaired == (), profile


def test_ineligible_holding_is_sold_even_without_drift() -> None:
    holdings = {**BASE_HOLDINGS, "TECHSOFT_EQ": 600, "CLOUDNINE_EQ": 100}  # risk 5 > ceiling 3
    pf = make_portfolio(80_000, holdings)
    p = _pm().propose(make_client(), pf, toy_market(), neutral_view(DAY, ""))
    sells = {o.instrument_id: o.quantity for o in p.orders if o.side is Side.SELL}
    assert sells.get("CLOUDNINE_EQ") == 100


def test_suspended_holding_is_never_traded() -> None:
    market = toy_market(overrides={"BANKCO_EQ": {"status": "suspended"}})
    client, pf = _all_cash(RiskProfile.MODERATE)
    pf = make_portfolio(500_000, {"BANKCO_EQ": 5000})  # 50% in one suspended stock
    p = _pm().propose(client, pf, market, neutral_view(DAY, ""))
    assert p.decision.action == "rebalance"
    assert all(o.instrument_id != "BANKCO_EQ" for o in p.orders)


def test_unknown_instrument_in_backend_answer_falls_back() -> None:
    log = DecisionLog()
    stub = StubBackend(RebalanceDecision(action="rebalance", target_weights={"MOONCOIN": 1.0}))
    client, pf = _all_cash(RiskProfile.MODERATE)
    p = _pm(stub, log).propose(client, pf, toy_market(), neutral_view(DAY, ""))
    assert log.count(DecisionOutcome.FALLBACK) == 1
    assert p.orders and all(o.instrument_id in universe().assets for o in p.orders)


def test_hostile_weights_still_only_produce_proposals_the_gate_rejects() -> None:
    """A backend may *propose* nonsense (over-risk, leveraged); the gate rejects it."""
    stub = StubBackend(RebalanceDecision(action="rebalance",
                                         target_weights={"CLOUDNINE_EQ": 3.0}))
    client, pf = _all_cash(RiskProfile.CONSERVATIVE)
    market = toy_market()
    p = _pm(stub).propose(client, pf, market, neutral_view(DAY, ""))
    assert [o.instrument_id for o in p.orders] == ["CLOUDNINE_EQ"]
    assert not p.orders[0].forced
    decision = ComplianceGate(ccfg()).review(list(p.orders), pf, client, market)
    assert decision.approved == ()


def test_proposal_is_deterministic() -> None:
    client, pf = _all_cash(RiskProfile.AGGRESSIVE)
    market = toy_market()
    view = _view(equity=0.3)
    assert _pm().propose(client, pf, market, view) == _pm().propose(client, pf, market, view)


def test_mismatched_portfolio_is_rejected() -> None:
    with pytest.raises(ValueError):
        _pm().propose(make_client(), make_portfolio(1000, client_id="OTHER"), toy_market(),
                      neutral_view(DAY, ""))


# --- weights -> orders: whatever the backend says ---------------------------------------------

_weights = st.dictionaries(st.sampled_from(universe().ids),
                           st.floats(0, 50, allow_nan=False, allow_infinity=False), max_size=10)


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(weights=_weights, action=st.sampled_from(["hold", "rebalance"]))
def test_orders_from_any_weights_are_well_formed(weights: dict[str, float], action: str) -> None:
    """For any target weights: never forced, right client/day/source, sells <= holdings."""
    pm = _pm()
    pf = base_portfolio()
    request = pm.build_request(make_client(), pf, toy_market(), neutral_view(DAY, ""))
    decision = RebalanceDecision(action=action, target_weights=weights)  # type: ignore[arg-type]
    orders = orders_from_decision(decision, request, PM_CFG.min_trade_value)
    if action == "hold":
        assert orders == []
    for o in orders:
        assert not o.forced and o.source == "portfolio_manager"
        assert (o.client_id, o.decision_day) == (CID, DAY)
        if o.side is Side.SELL:
            assert o.quantity <= pf.quantity(o.instrument_id)
    assert len({o.instrument_id for o in orders}) == len(orders)


def test_small_adjustments_are_skipped_but_full_exits_are_not() -> None:
    pm = _pm()
    pf = make_portfolio(1_000_000 - 1000, {"GOLD_ETF": 10})  # 1,000 INR position
    request = pm.build_request(make_client(), pf, toy_market(), neutral_view(DAY, ""))
    total = request.total_value
    tiny = float((Decimal(1000) + Decimal(100)) / total)  # +100 INR: below min_trade_value
    keep = orders_from_decision(RebalanceDecision(action="rebalance",
                                                  target_weights={"GOLD_ETF": tiny}),
                                request, PM_CFG.min_trade_value)
    assert keep == []
    exit_ = orders_from_decision(RebalanceDecision(action="rebalance", target_weights={}),
                                 request, PM_CFG.min_trade_value)
    assert [(o.side, o.instrument_id, o.quantity) for o in exit_] == [(Side.SELL, "GOLD_ETF", 10)]
    assert to_money(total) == to_money(1_000_000)
