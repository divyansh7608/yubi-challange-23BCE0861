"""Baseline strategies: same pipeline, only the Portfolio Manager's answer differs."""

from __future__ import annotations

import time

import pytest
from pydantic import ValidationError

from portfolio_sim.agents import PortfolioManager, neutral_view
from portfolio_sim.backends import DecisionLog, DecisionRunner
from portfolio_sim.backends.baselines import BaselineBackend
from portfolio_sim.compliance import ComplianceGate
from portfolio_sim.config_io import load_yaml
from portfolio_sim.domain import Side
from portfolio_sim.sim.pool import run_isolated, run_with_deadline
from portfolio_sim.sim.settings import RunSettings
from tests.unit.agent_factories import agents_cfg, rule_backend
from tests.unit.client_factories import SIM_YAML
from tests.unit.compliance_factories import (
    BASE_HOLDINGS,
    DAY,
    ccfg,
    make_client,
    make_portfolio,
    toy_market,
)
from tests.unit.market_factories import CONFIG_DIR

PERIOD = 21


def propose(strategy: str, portfolio, day: int = DAY):
    runner = DecisionRunner(BaselineBackend(agents_cfg(), strategy, PERIOD), DecisionLog(),
                            fallback=rule_backend())
    pm = PortfolioManager(runner, agents_cfg().portfolio_manager, ccfg())
    market = toy_market(day=day)
    return pm.propose(make_client(), portfolio, market, neutral_view(day, "")), market


def drifted():
    """Far over target in one stock, hardly any idle cash."""
    return make_portfolio(80_000, {**BASE_HOLDINGS, "BANKCO_EQ": 4000})


@pytest.mark.parametrize("strategy", ["buy_and_hold", "monthly_rebalance"])
def test_onboarding_invests_cash_and_passes_the_gate(strategy: str) -> None:
    pf = make_portfolio(1_000_000)
    p, market = propose(strategy, pf)
    assert p.orders and all(o.side is Side.BUY and not o.forced for o in p.orders)
    decision = ComplianceGate(ccfg()).review(list(p.orders), pf, make_client(), market)
    assert decision.rejected == () and len(decision.approved) == len(p.orders)


def test_buy_and_hold_never_rebalances_a_drifted_account() -> None:
    p, _ = propose("buy_and_hold", drifted(), day=PERIOD)
    assert p.decision.action == "hold" and p.orders == ()


def test_monthly_rebalances_only_on_its_days() -> None:
    off, _ = propose("monthly_rebalance", drifted(), day=PERIOD + 1)
    on, _ = propose("monthly_rebalance", drifted(), day=PERIOD)
    assert off.orders == ()
    assert any(o.side is Side.SELL for o in on.orders)


def test_new_cash_is_invested_without_selling() -> None:
    p, _ = propose("buy_and_hold", make_portfolio(600_000, BASE_HOLDINGS))
    assert p.orders and all(o.side is Side.BUY for o in p.orders)


def test_ineligible_holding_is_sold_and_nothing_else() -> None:
    p, _ = propose("buy_and_hold",
                   make_portfolio(80_000, {**BASE_HOLDINGS, "CLOUDNINE_EQ": 100}))
    assert [(o.instrument_id, o.side, o.quantity) for o in p.orders] == [
        ("CLOUDNINE_EQ", Side.SELL, 100)]


def test_unknown_strategy_is_refused() -> None:
    with pytest.raises(ValueError, match="strategy"):
        BaselineBackend(agents_cfg(), "momentum", PERIOD)


def test_strategy_settings() -> None:
    with pytest.raises(ValidationError, match="baseline"):
        RunSettings(backend="llm", strategy="buy_and_hold")
    data = load_yaml(SIM_YAML)
    kw = {"config": SIM_YAML, "universe": CONFIG_DIR / "universe.yaml"}
    agentic = RunSettings(**kw).resolve(data)
    hold = RunSettings(strategy="buy_and_hold", **kw).resolve(data)
    monthly = RunSettings(strategy="monthly_rebalance", **kw).resolve(data)
    assert (hold.cadence, monthly.cadence) == (agentic.cadence,
                                               data["compliance"]["days_per_month"])
    assert len({agentic.run_id(), hold.run_id(), monthly.run_id()}) == 3


# --- worker processes (spawn, as on Windows) ------------------------------------------------------


def test_one_failing_job_does_not_stop_the_others() -> None:
    results, failures = run_isolated(int, {"ok": "3", "bad": "x"}, 2)
    assert results == {"ok": 3} and "ValueError" in failures["bad"]


def test_deadline_kills_unfinished_jobs() -> None:
    started = time.monotonic()
    results, failures = run_with_deadline(time.sleep, {"quick": 0, "stuck": 120}, 2, 10.0)
    assert time.monotonic() - started < 60
    assert list(results) == ["quick"] and "time budget" in failures["stuck"]


def test_no_time_left_runs_nothing() -> None:
    results, failures = run_with_deadline(time.sleep, {"a": 60}, 1, -1.0)
    assert results == {} and "time budget" in failures["a"]
