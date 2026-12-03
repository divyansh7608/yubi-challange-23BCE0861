"""Shared helpers for compliance tests.

* ``toy_market``: the shipped universe with every price = 100 (easy arithmetic), optional per-asset
  overrides of the **as-of-day** state (risk_score, status) and prices, and the prior covariance.
  Its average daily volumes are pinned to ``TEST_ADV`` (independent of the shipped liquidity
  calibration), so H7 limits bind at sizes the compliance tests can reach.
* ``real_market``: a MarketContext built from the shipped simulator (seeded, optional scenario).
* ``base_portfolio``: a fully compliant moderate portfolio worth exactly 1,000,000.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from decimal import Decimal
from functools import cache
from typing import Any

from portfolio_sim.clients import build_ips
from portfolio_sim.compliance import (
    AccountContext,
    BatchEvaluator,
    ComplianceConfig,
    MarketContext,
    ProjectedState,
    Rule,
    load_compliance_config,
    prior_covariance,
    project,
    state_of,
)
from portfolio_sim.domain import (
    Asset,
    Client,
    Holding,
    LiquidityNeed,
    Order,
    Portfolio,
    RiskProfile,
    Side,
    to_money,
)
from portfolio_sim.market import MarketState
from tests.unit.client_factories import SIM_YAML, clients_config
from tests.unit.market_factories import scenario, simulate, universe

D = Decimal
DAY = 5
CID = "C1"

TEST_ADV: dict[str, int] = {
    "LIQUID_FUND": 5_000_000, "GSEC_2Y": 1_000_000, "GSEC_5Y": 1_000_000, "GSEC_10Y": 1_000_000,
    "SDL_10Y": 400_000, "AAA_CORP_1": 50_000, "AAA_CORP_2": 50_000, "AAA_CORP_3": 50_000,
    "AA_CORP_1": 30_000, "AA_CORP_2": 30_000, "AA_CORP_3": 30_000, "BBB_CORP_1": 15_000,
    "BBB_CORP_2": 15_000, "BBB_CORP_3": 15_000, "BANKCO_EQ": 500_000, "LENDCO_EQ": 200_000,
    "INSURECO_EQ": 400_000, "TECHSOFT_EQ": 500_000, "CODEWORKS_EQ": 200_000,
    "CLOUDNINE_EQ": 80_000, "OILGAS_EQ": 500_000, "POWERGRID_EQ": 500_000, "SOLARX_EQ": 80_000,
    "SMOKECO_EQ": 400_000, "LEAFCO_EQ": 150_000, "PHARMACO_EQ": 400_000, "GENOMIX_EQ": 80_000,
    "CONSUMERCO_EQ": 500_000, "FOODWORKS_EQ": 200_000, "AUTOMAKER_EQ": 400_000,
    "EVMOTORS_EQ": 80_000, "AUTOPARTS_EQ": 150_000, "STEELCO_EQ": 400_000,
    "MINERCO_EQ": 150_000, "GOLD_ETF": 400_000,
}
"""Test-only ADV per instrument (units/day; e.g. AAA_CORP_1 -> H7 cap 5,000 at 10%)."""


@cache
def ccfg() -> ComplianceConfig:
    """Shipped compliance config."""
    return load_compliance_config(SIM_YAML)


def toy_market(
    day: int = DAY,
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
    prices: Mapping[str, Decimal] | None = None,
) -> MarketContext:
    """Shipped universe at price 100 (or ``prices``) with as-of-day attribute ``overrides``."""
    assets: dict[str, Asset] = {}
    for iid, a in universe().assets.items():
        a = a.model_copy(update={"avg_daily_volume": TEST_ADV[iid]})
        if overrides and iid in overrides:
            a = Asset.model_validate({**a.model_dump(), **overrides[iid]})
        assets[iid] = a
    px = {iid: (prices or {}).get(iid, D(100)) for iid in assets}
    state = MarketState(day=day, assets=assets, open=px, close=px)
    cov = prior_covariance(universe().ids, assets, ccfg().risk_model)
    return MarketContext(state=state, covariance=cov)


@cache
def _real_path(seed: int, scenario_name: str | None, n_days: int) -> Any:
    return simulate(seed=seed, sc=scenario(scenario_name) if scenario_name else None,
                    n_days=n_days)


def real_market(day: int, seed: int = 42, scenario_name: str | None = None,
                n_days: int = 504) -> MarketContext:
    """MarketContext from the shipped simulator on ``day``."""
    path = _real_path(seed, scenario_name, n_days)
    return MarketContext.build(path.state_at(day), path.history(day), ccfg())


def make_client(
    profile: RiskProfile = RiskProfile.MODERATE,
    *,
    client_id: str = CID,
    excluded_sectors: Iterable[str] = (),
    excluded_instruments: Iterable[str] = (),
    liquidity_needs: Iterable[LiquidityNeed] = (),
) -> Client:
    """A client whose IPS is the shipped template for ``profile`` plus the given extras."""
    t = clients_config().template(profile)
    ips = build_ips(t, excluded_sectors=excluded_sectors,
                    excluded_instruments=excluded_instruments, liquidity_needs=liquidity_needs)
    return Client(client_id=client_id, name="Test", risk_profile=profile,
                  max_risk_score=t.max_risk_score, ips=ips)


def make_portfolio(cash: Decimal | int | str, holdings: Mapping[str, int] | None = None,
                   client_id: str = CID) -> Portfolio:
    """Portfolio with ``cash`` and ``{instrument: quantity}``."""
    return Portfolio(
        client_id=client_id,
        cash=to_money(cash),
        holdings={i: Holding(instrument_id=i, quantity=q) for i, q in (holdings or {}).items()},
    )


BASE_HOLDINGS: dict[str, int] = {
    # govt 30%
    "GSEC_5Y": 3000,
    # corp 20%: LENDCO 7%, POWERGRID 7%, CONSUMERCO 6%
    "AA_CORP_1": 700, "AAA_CORP_2": 700, "AA_CORP_3": 600,
    # equity 37%
    "BANKCO_EQ": 700, "TECHSOFT_EQ": 700, "OILGAS_EQ": 700, "PHARMACO_EQ": 700,
    "AUTOMAKER_EQ": 600, "STEELCO_EQ": 300,
    # gold 5%
    "GOLD_ETF": 500,
}


def base_portfolio(client_id: str = CID) -> Portfolio:
    """Compliant moderate portfolio at price 100: 80k cash + 920k holdings = 1,000,000."""
    return make_portfolio(80_000, BASE_HOLDINGS, client_id)


_SEQ = iter(range(1, 10**9))


def order(
    iid: str,
    side: Side | str,
    qty: int,
    *,
    oid: str | None = None,
    day: int = DAY,
    client_id: str = CID,
    forced: bool = False,
    source: str = "agent",
) -> Order:
    """An Order with sensible defaults (unique id unless ``oid`` is given)."""
    return Order(
        order_id=oid or f"O{next(_SEQ):06d}",
        client_id=client_id,
        instrument_id=iid,
        side=Side(side),
        quantity=qty,
        decision_day=day,
        source=source,
        forced=forced,
    )


def evaluator(
    rules: Iterable[Rule],
    before: Portfolio,
    client: Client,
    market: MarketContext,
    account: AccountContext | None = None,
    adv_used: Mapping[str, int] | None = None,
    forced: bool = False,
) -> BatchEvaluator:
    """A BatchEvaluator for a subset of rules."""
    return BatchEvaluator(
        state_of(before, market.state), client, market, account or AccountContext(), ccfg(),
        tuple(rules), adv_used or {}, forced,
    )


def rule_ids(violations: Iterable[Any]) -> set[str]:
    """The rule ids of some violations."""
    return {v.rule_id for v in violations}


def apply_orders(before: Portfolio, orders: Iterable[Order], market: MarketContext) -> Portfolio:
    """Portfolio after filling ``orders`` at the day-t close with the real cost + slippage bps.

    A stand-in for Phase 6 execution. Deliberately *not* the gate's cash projection: its
    ``price_buffer`` is a safety margin for H4/H5, not a model of where fills happen.
    """
    no_buffer = ccfg().model_copy(update={"price_buffer": D(0)})
    after: ProjectedState = project(state_of(before, market.state), orders, market.state,
                                    no_buffer)
    return make_portfolio(after.cash, dict(after.quantities), before.client_id)
