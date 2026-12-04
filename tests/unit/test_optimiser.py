"""The fallback cure search (:mod:`portfolio_sim.compliance.optimiser`) and its use by the
planner. All use ``toy_market`` (every price 100)."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from portfolio_sim.compliance import ComplianceGate, ComplianceMonitor, MarketContext
from portfolio_sim.compliance.context import AccountContext, reserve_required
from portfolio_sim.compliance.corrective import CorrectivePlanner, plan_corrective
from portfolio_sim.compliance.optimiser import CureProblem, solve_qp
from portfolio_sim.compliance.projection import state_of
from portfolio_sim.compliance.rules import RuleContext
from portfolio_sim.domain import Client, LiquidityNeed, Portfolio
from tests.unit.compliance_factories import (
    BASE_HOLDINGS,
    apply_orders,
    ccfg,
    make_client,
    make_portfolio,
    toy_market,
)


def _ctx(client: Client, market: MarketContext) -> RuleContext:
    account = AccountContext()
    return RuleContext(market=market, account=account, config=ccfg(),
                       reserve=reserve_required(client, market.day, account, ccfg()),
                       adv_used={}, forced=True)


def test_solve_qp_finds_the_known_optimum_and_rejects_infeasible_problems() -> None:
    # closest point to (1, 0) on x + y = 1 with x <= 0.25 is (0.25, 0.75)
    a = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    x = solve_qp(np.eye(2), -np.array([1.0, 0.0]), a,
                 np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.25, 1.0]))
    assert x is not None
    assert x == pytest.approx([0.25, 0.75], abs=1e-3)
    assert solve_qp(np.eye(2), np.zeros(2), a,
                    np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.25, 0.25])) is None


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    cash=st.integers(min_value=0, max_value=400_000),
    scales=st.lists(st.floats(min_value=0.0, max_value=3.0),
                    min_size=len(BASE_HOLDINGS), max_size=len(BASE_HOLDINGS)),
)
def test_any_solution_returned_satisfies_every_constraint(cash: int, scales: list[float]) -> None:
    holdings = {i: int(q * s) for (i, q), s in zip(BASE_HOLDINGS.items(), scales, strict=True)
                if int(q * s) > 0}
    client, market = make_client(excluded_sectors={"METALS"}), toy_market()
    state = state_of(make_portfolio(cash + 1_000, holdings), market.state)
    problem = CureProblem(state, client, _ctx(client, market), 0.01)
    target = float(client.ips.max_portfolio_volatility) * 0.99
    x = problem.closest(target)
    if x is None:
        return
    values = problem.a @ x
    assert np.all(values >= problem.lower - 1e-4)
    assert np.all(values <= problem.upper + 1e-4)
    assert problem.volatility(x) <= target


def _cure_with_idle_planner(
    monkeypatch: pytest.MonkeyPatch, client: Client, pf: Portfolio, market: MarketContext
) -> tuple[Portfolio, object]:
    """Corrective batch when the step-by-step planner proposes nothing at all."""
    monkeypatch.setattr(CorrectivePlanner, "plan", lambda self: self.w)
    orders, _ = plan_corrective(state_of(pf, market.state), client, _ctx(client, market))
    decision = ComplianceGate(ccfg()).review_forced(orders, pf, client, market)
    return apply_orders(pf, [a.order for a in decision.approved], market), decision


def test_fallback_cures_when_the_step_by_step_plan_leaves_the_breach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, market = make_client(excluded_sectors={"METALS"}), toy_market()
    pf = make_portfolio(80_000, BASE_HOLDINGS)
    monitor = ComplianceMonitor(ccfg())
    assert {b.key for b in monitor.detect(pf, client, market)} == {"STEELCO_EQ"}
    after, decision = _cure_with_idle_planner(monkeypatch, client, pf, market)
    assert monitor.detect(after, client, market) == ()
    assert decision.rejected == () and decision.repaired == ()
    assert decision.permitted_deviations == ()


def test_an_empty_account_with_a_withdrawal_due_does_not_crash_the_planner() -> None:
    """Hypothesis found a division by zero in the solver for a zero-value account (H5)."""
    client = make_client(liquidity_needs=[LiquidityNeed(day=5, amount=Decimal(1), description="")])
    market = toy_market()
    state = state_of(make_portfolio(0), market.state)
    assert plan_corrective(state, client, _ctx(client, market))[0] == []


def test_fallback_does_nothing_unsafe_when_no_compliant_portfolio_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every government bond excluded: the govt minimum (20%) cannot be met by any portfolio."""
    govt = {"GSEC_2Y", "GSEC_5Y", "GSEC_10Y", "SDL_10Y"}
    client, market = make_client(excluded_instruments=govt), toy_market()
    state = state_of(make_portfolio(80_000, BASE_HOLDINGS), market.state)
    assert CureProblem(state, client, _ctx(client, market), 0.01).closest(0.099) is None
    after, decision = _cure_with_idle_planner(
        monkeypatch, client, make_portfolio(80_000, BASE_HOLDINGS), market)
    assert decision.approved == ()  # the (idle) step-by-step plan stands
    assert after.cash == 80_000
