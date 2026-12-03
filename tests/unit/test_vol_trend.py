"""Trend-aware B4 cure target and IPS-conflict reporting of the corrective planner (Phase 9).

Most tests use a rank-1 covariance in which only equities are volatile and perfectly
correlated with volatility ``sigma``: portfolio volatility is then exactly ``sigma * w_equity``,
so every expected number below can be checked by hand.
"""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from portfolio_sim.compliance import (
    AccountContext,
    ComplianceGate,
    ComplianceMonitor,
    Covariance,
    MarketContext,
    RuleContext,
    reserve_required,
    state_of,
)
from portfolio_sim.compliance.config import VolTrendConfig
from portfolio_sim.compliance.corrective import CorrectivePlanner
from portfolio_sim.compliance.projection import class_weights, instrument_weights
from portfolio_sim.compliance.risk_model import estimate_covariance, portfolio_volatility
from portfolio_sim.domain import AssetClass, Client, Portfolio
from tests.unit.compliance_factories import (
    DAY,
    apply_orders,
    ccfg,
    make_client,
    make_portfolio,
    real_market,
    toy_market,
)

D = Decimal

# Moderate client (ceiling 0.10; equity band [0.25, 0.45]) at price 100, total 1,000,000:
# cash 14.5%, govt 39.5%, corp 22% (issuers 7.5/7.5/7%, all strictly under the 8% limit),
# equity 20% (below its 25% minimum), gold 4%.
HOLDINGS = {
    "GSEC_5Y": 3950,
    "AAA_CORP_1": 750, "AAA_CORP_2": 750, "AA_CORP_3": 700,
    "TECHSOFT_EQ": 700, "PHARMACO_EQ": 700, "OILGAS_EQ": 600,
    "GOLD_ETF": 400,
}


def _portfolio() -> Portfolio:
    return make_portfolio(145_000, HOLDINGS)


def _rank1(sigma: float) -> Covariance:
    m = toy_market()
    ids = m.covariance.ids
    v = np.array([sigma if m.state.assets[i].asset_class is AssetClass.EQUITY else 0.0
                  for i in ids])
    return Covariance(ids=ids, matrix=np.outer(v, v), source="sample")


def _market(sigma: float, lagged_sigma: float | None, lagged_source: str = "sample"
            ) -> MarketContext:
    lagged = None
    if lagged_sigma is not None:
        c = _rank1(lagged_sigma)
        lagged = Covariance(ids=c.ids, matrix=c.matrix, source=lagged_source)  # type: ignore[arg-type]
    return MarketContext(state=toy_market().state, covariance=_rank1(sigma),
                         lagged_covariance=lagged)


def _planner(market: MarketContext, client: Client | None = None,
             pf: Portfolio | None = None) -> CorrectivePlanner:
    cfg, client, pf = ccfg(), client or make_client(), pf or _portfolio()
    acct = AccountContext()
    ctx = RuleContext(market=market, account=acct, config=cfg,
                      reserve=reserve_required(client, DAY, acct, cfg), adv_used={}, forced=True)
    return CorrectivePlanner(state_of(pf, market.state), client, ctx)


def _vol(pf: Portfolio, market: MarketContext) -> float:
    return portfolio_volatility(instrument_weights(state_of(pf, market.state).valuation),
                                market.covariance)


def _equity_weight(pf: Portfolio, market: MarketContext) -> Decimal:
    return class_weights(state_of(pf, market.state).valuation, market.state.assets,
                         D(0))[AssetClass.EQUITY]


# --- config & context -----------------------------------------------------------------------


def test_shipped_config_has_vol_trend() -> None:
    vt = ccfg().vol_trend
    assert vt is not None and vt.lag_days >= 1
    assert D(0) <= vt.max_extra_margin < D("0.5") and vt.sensitivity >= 0


@pytest.mark.parametrize("bad", [
    {"lag_days": 0, "sensitivity": 1.0, "max_extra_margin": 0.1},
    {"lag_days": 5, "sensitivity": -1.0, "max_extra_margin": 0.1},
    {"lag_days": 5, "sensitivity": 1.0, "max_extra_margin": 0.5},
    {"lag_days": 5, "sensitivity": 1.0, "max_extra_margin": 0.1, "extra": 1},
])
def test_vol_trend_config_validation(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        VolTrendConfig.model_validate(bad)


def test_history_upto_is_an_earlier_view() -> None:
    from tests.unit.compliance_factories import _real_path

    h = _real_path(42, None, 504).history(100)
    early = h.upto(60)
    assert early.day == 60 and early.close.shape[0] == 61
    assert np.array_equal(early.close, h.close[:61])
    with pytest.raises(IndexError):
        h.upto(101)
    with pytest.raises(IndexError):
        h.upto(-1)


def test_lagged_covariance_is_the_estimate_of_lag_days_ago() -> None:
    lag = ccfg().vol_trend.lag_days  # type: ignore[union-attr]
    assert real_market(lag - 1).lagged_covariance is None
    from tests.unit.compliance_factories import _real_path

    path = _real_path(42, None, 504)
    m = real_market(150)
    expected = estimate_covariance(path.history(150 - lag), m.state.assets, ccfg().risk_model,
                                   ccfg().days_per_year)
    assert m.lagged_covariance is not None
    assert np.array_equal(m.lagged_covariance.matrix, expected.matrix)


# --- trend margin -----------------------------------------------------------------------------


@pytest.mark.parametrize(("sigma", "lagged", "expected"), [
    (0.44, 0.44, D(0)),                   # flat
    (0.40, 0.44, D(0)),                   # falling
    (0.44, 0.43, D(0.44 / 0.43 - 1)),     # rising ~2.3%
    (0.44, 0.30, D("0.10")),              # rising ~47%: capped at max_extra_margin
    (0.44, None, D(0)),                   # no lagged estimate yet
])
def test_trend_margin(sigma: float, lagged: float | None, expected: Decimal) -> None:
    got = _planner(_market(sigma, lagged)).trend_margin
    assert abs(got - expected) < D("1e-9")


def test_trend_margin_ignores_a_prior_estimate() -> None:
    assert _planner(_market(0.44, 0.30, lagged_source="prior")).trend_margin == 0


def test_trend_margin_zero_without_config() -> None:
    cfg = ccfg().model_copy(update={"vol_trend": None})
    market, client, pf = _market(0.44, 0.30), make_client(), _portfolio()
    acct = AccountContext()
    ctx = RuleContext(market=market, account=acct, config=cfg,
                      reserve=reserve_required(client, DAY, acct, cfg), adv_used={}, forced=True)
    assert CorrectivePlanner(state_of(pf, market.state), client, ctx).trend_margin == 0


@settings(max_examples=60, deadline=None)
@given(sigma=st.floats(0.05, 1.0), lagged=st.floats(0.05, 1.0))
def test_trend_margin_bounded(sigma: float, lagged: float) -> None:
    m = _planner(_market(sigma, lagged)).trend_margin
    cap = ccfg().vol_trend.max_extra_margin  # type: ignore[union-attr]
    assert D(0) <= m <= cap
    if sigma > lagged * (1 + 1e-9):
        assert m > 0
    else:  # flat or falling, up to float rounding
        assert m < D("1e-8")


# --- the cure ---------------------------------------------------------------------------------


def _b4_world(lagged_sigma: float) -> tuple[MarketContext, Client, Portfolio]:
    """Equity 40% (in band) with sigma 0.30: vol 0.12 > ceiling 0.10 -> B4 breach only.
    Cash 8%, govt 30%, corp 20%, equity 40% (six issuers <= 7%), gold 2% of 1,000,000."""
    holdings = {"GSEC_5Y": 3000, "AAA_CORP_1": 700, "AAA_CORP_2": 700, "AA_CORP_3": 600,
                "TECHSOFT_EQ": 700, "PHARMACO_EQ": 700, "OILGAS_EQ": 700, "INSURECO_EQ": 700,
                "STEELCO_EQ": 600, "AUTOMAKER_EQ": 600, "GOLD_ETF": 200}
    pf = make_portfolio(80_000, holdings)
    market = MarketContext(state=toy_market().state, covariance=_rank1(0.30),
                           lagged_covariance=_rank1(lagged_sigma))
    return market, make_client(), pf


@pytest.mark.parametrize("lagged_sigma", [0.30, 0.25])
def test_b4_cure_reaches_the_trend_adjusted_target(lagged_sigma: float) -> None:
    market, client, pf = _b4_world(lagged_sigma)
    mon, gate = ComplianceMonitor(ccfg()), ComplianceGate(ccfg())
    assert {b.rule_id for b in mon.detect(pf, client, market)} == {"B4"}
    planner = _planner(market, client, pf)
    margin = planner.trend_margin
    assert (margin > 0) == (lagged_sigma < 0.30)
    orders = mon.corrective_orders(pf, client, market)
    d = gate.review_forced(orders, pf, client, market)
    after = apply_orders(pf, [a.order for a in d.approved], market)
    target = float(client.ips.max_portfolio_volatility * (1 - ccfg().cure_margin - margin))
    assert _vol(after, market) <= target + 1e-6  # (integer quantities: tiny rounding slack)
    assert not [b for b in mon.detect(after, client, market) if b.rule_id == "B4"]


def test_rising_trend_cures_deeper_than_flat() -> None:
    vols = []
    for lagged_sigma in (0.30, 0.25):
        market, client, pf = _b4_world(lagged_sigma)
        orders = ComplianceMonitor(ccfg()).corrective_orders(pf, client, market)
        d = ComplianceGate(ccfg()).review_forced(orders, pf, client, market)
        vols.append(_vol(apply_orders(pf, [a.order for a in d.approved], market), market))
    assert vols[1] < vols[0]


# --- IPS conflict reporting ---------------------------------------------------------------------


def test_class_min_refill_capped_by_ceiling_is_reported_as_a_conflict() -> None:
    """Equity 20% < min 25%, sigma 0.44: refilling to min + margin (26%) would mean vol 0.114
    > the 0.099 target, so the refill stops at ~22.5% (vol <= 0.099) and the planner records an
    IPS conflict on B3 equity:min. The breach stays open; the clock is not paused."""
    market, client, pf = _market(0.44, 0.44), make_client(), _portfolio()
    mon = ComplianceMonitor(ccfg())
    breaches = mon.scan(pf, client, market)
    assert {(b.rule_id, b.key) for b in breaches} == {("B3", "equity:min")}
    orders = mon.corrective_orders(pf, client, market)
    mon.corrective_orders(pf, client, market)  # a second call on the same day counts once
    (entry,) = mon.open_breaches()
    assert entry.conflict_days == 1 and entry.age(DAY) == 0
    d = ComplianceGate(ccfg()).review_forced(orders, pf, client, market)
    after = apply_orders(pf, [a.order for a in d.approved], market)
    assert D("0.20") < _equity_weight(after, market) < D("0.25")
    assert _vol(after, market) <= 0.099 + 1e-6


def test_feasible_refill_records_no_conflict() -> None:
    market, client, pf = _market(0.25, 0.25), make_client(), _portfolio()
    mon = ComplianceMonitor(ccfg())
    mon.scan(pf, client, market)
    orders = mon.corrective_orders(pf, client, market)
    (entry,) = mon.open_breaches()
    assert entry.conflict_days == 0
    d = ComplianceGate(ccfg()).review_forced(orders, pf, client, market)
    after = apply_orders(pf, [a.order for a in d.approved], market)
    assert _equity_weight(after, market) >= D("0.25")
    assert mon.detect(after, client, market) == ()


# --- class-over-max proceeds must not create a volatility breach --------------------------------

# cash 8%, govt 45% (over its 40% max), corp 20.5%, equity 24.5% (under its 25% min), gold 2%.
_GOVT_OVER = {
    "GSEC_5Y": 4500,
    "AAA_CORP_1": 700, "AAA_CORP_2": 700, "AA_CORP_3": 650,
    "TECHSOFT_EQ": 450, "PHARMACO_EQ": 400, "OILGAS_EQ": 400, "INSURECO_EQ": 400,
    "STEELCO_EQ": 400, "AUTOMAKER_EQ": 400,
    "GOLD_ETF": 200,
}


def _cure_govt_over(sigma: float) -> tuple[Portfolio, Portfolio, MarketContext, Client]:
    market, client = _market(sigma, sigma), make_client()
    pf = make_portfolio(80_000, _GOVT_OVER)
    orders = ComplianceMonitor(ccfg()).corrective_orders(pf, client, market)
    d = ComplianceGate(ccfg()).review_forced(orders, pf, client, market)
    return pf, apply_orders(pf, [a.order for a in d.approved], market), market, client


def test_over_max_proceeds_do_not_create_a_volatility_breach() -> None:
    """Regression (found by the adversarial run, C004 day 32). Volatility starts under the
    ceiling (0.098), govt is over its max. Reinvesting the proceeds in underweight *equity* made
    the planned volatility exceed the ceiling; the planner then sold equity below its minimum,
    which the gate refuses (B4 not actually breached), and the repair dropped the govt sale too."""
    before, after, market, client = _cure_govt_over(0.40)
    mon = ComplianceMonitor(ccfg())
    assert {b.key for b in mon.detect(before, client, market)} == {"govt_bond:max", "equity:min"}
    assert not _planner(market, client, before).starts_over_ceiling
    assert "govt_bond:max" not in {b.key for b in mon.detect(after, client, market)}
    assert _vol(after, market) <= float(client.ips.max_portfolio_volatility)
    assert _equity_weight(after, market) >= _equity_weight(before, market)


@settings(max_examples=40, deadline=None)
@given(sigma=st.floats(0.10, 0.40))
def test_over_max_cure_succeeds_and_never_breaches_the_ceiling(sigma: float) -> None:
    _, after, market, client = _cure_govt_over(sigma)
    keys = {b.key for b in ComplianceMonitor(ccfg()).detect(after, client, market)}
    assert "govt_bond:max" not in keys and "portfolio" not in keys
