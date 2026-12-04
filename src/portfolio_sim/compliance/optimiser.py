"""Fallback cure search: the compliant portfolio closest to today's (deterministic, numpy only).

The step-by-step planner in :mod:`.corrective` fixes one breach at a time and can fail although a
compliant portfolio exists (e.g. room for a stock is used up by the same issuer's bond, or
volatility needs several classes to move at once). This module states the whole cure as one convex
problem over weights ``x`` (instruments + raw cash, as fractions of the account value)::

    minimise    |x - w_today|^2 / 2  +  lam * x' Cov x / 2
    subject to  lower <= A x <= upper        (every H/B rule that is linear in the weights)

and searches the smallest ``lam >= 0`` whose solution meets the volatility target (B4). The linear
constraints are: sum = 1; no short; banned holdings (H1/H2) = 0; suspended positions fixed;
non-active instruments not bought; raw cash >= reserve + margin; issuer and sector limits; asset
class bands on the earmarked base. Limits are tightened by ``margin``.

Solved with ADMM (the OSQP iteration). The solution is only a *suggestion*: the caller verifies it
with the real rule code and the ComplianceGate reviews it like any other batch, so an inaccurate or
failed solve can never make a trade unsafe.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

import numpy as np

from portfolio_sim.domain import AssetClass, AssetStatus, Client

from .projection import ProjectedState
from .rules import RuleContext

_RHO = 0.1  # ADMM step size for inequality rows
_RHO_EQ = 100.0  # equality rows (lower == upper) need a much stiffer penalty
_SIGMA = 1e-6
_ALPHA = 1.6  # over-relaxation
_MAX_ITERS = 4000
_CHECK_EVERY = 25
_TOL = 2e-5  # weight units (0.2 basis points); far below any cure margin
_LAMBDA_MAX = 1e4
_LAMBDA_STEPS = 16


def solve_qp(
    p: np.ndarray, q: np.ndarray, a: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray | None:
    """``argmin x'Px/2 + q'x`` s.t. ``lower <= a x <= upper``; None if not converged (which
    includes an infeasible problem)."""
    rho = np.where(upper - lower < 1e-12, _RHO_EQ, _RHO)
    kkt = np.linalg.inv(p + _SIGMA * np.eye(len(q)) + a.T @ (rho[:, None] * a))
    x = np.zeros(len(q))
    z = np.clip(np.zeros(len(lower)), lower, upper)
    y = np.zeros(len(lower))
    for it in range(1, _MAX_ITERS + 1):
        xt = kkt @ (_SIGMA * x - q + a.T @ (rho * z - y))
        x = _ALPHA * xt + (1 - _ALPHA) * x
        relaxed = _ALPHA * (a @ xt) + (1 - _ALPHA) * z
        z = np.clip(relaxed + y / rho, lower, upper)
        y = y + rho * (relaxed - z)
        if it % _CHECK_EVERY == 0:
            primal = np.max(np.abs(a @ x - z))
            dual = np.max(np.abs(p @ x + q + a.T @ y))
            if primal < _TOL and dual < _TOL:
                return x
    return None


class CureProblem:
    """The linear constraints and covariance of one account on one day."""

    def __init__(
        self, state: ProjectedState, client: Client, ctx: RuleContext, margin: float,
        relaxed: Collection[AssetClass] = (),
    ) -> None:
        """``relaxed`` classes have no minimum (permitted by the IPS precedence)."""
        assets = ctx.market.state.assets
        cov = ctx.market.covariance
        ips = client.ips
        total = float(state.valuation.total)
        self.ids: Sequence[str] = tuple(sorted(assets))
        n = len(self.ids) + 1  # last variable = raw cash
        held = {i: float(v) / total for i, v in state.valuation.values.items()}
        self.w0 = np.array([held.get(i, 0.0) for i in self.ids]
                           + [float(state.valuation.cash) / total])
        self.cov = np.zeros((n, n))
        pos = [cov.index(i) for i in self.ids]
        self.cov[:-1, :-1] = np.asarray(cov.matrix)[np.ix_(pos, pos)]

        rows: list[np.ndarray] = []
        low: list[float] = []
        high: list[float] = []

        def add(row: np.ndarray, lo: float, hi: float) -> None:
            rows.append(row)
            low.append(lo)
            high.append(max(lo, hi))

        for k, iid in enumerate(self.ids):
            a = assets[iid]
            unit = np.eye(n)[k]
            current = float(self.w0[k])
            if a.status is AssetStatus.SUSPENDED:
                add(unit, current, current)
            elif (iid in ips.excluded_instruments or a.sector in ips.excluded_sectors
                  or a.risk_score > client.max_risk_score):
                add(unit, 0.0, 0.0)
            elif a.status is not AssetStatus.ACTIVE:
                add(unit, 0.0, current)
            else:
                add(unit, 0.0, 1.0)

        reserve = float(ctx.reserve) / total
        add(np.eye(n)[-1], reserve + margin, 1.0)
        add(np.ones(n), 1.0, 1.0)

        exempt = ctx.config.concentration_exempt_sectors
        for attr, limit in (("issuer", float(ips.max_issuer_weight)),
                            ("sector", float(ips.max_sector_weight))):
            keys = sorted({getattr(a, attr) for a in assets.values() if a.sector not in exempt})
            for key in keys:
                members = np.array([
                    float(getattr(assets[i], attr) == key and assets[i].sector not in exempt)
                    for i in self.ids] + [0.0])
                stuck = sum(float(self.w0[k]) for k, i in enumerate(self.ids)
                            if members[k] and assets[i].status is AssetStatus.SUSPENDED)
                add(members, 0.0, max(limit - margin, stuck))

        investable = 1.0 - reserve
        for cls in AssetClass:
            members = np.array([float(assets[i].asset_class is cls) for i in self.ids]
                               + [float(cls is AssetClass.CASH)])
            band = ips.bands[cls]
            earmark = reserve if cls is AssetClass.CASH else 0.0
            lo = float(band.min) + margin if band.min > 0 and cls not in relaxed else 0.0
            hi = float(band.max) - margin if band.max > 0 else 0.0
            add(members, lo * investable + earmark, hi * investable + earmark)

        self.a = np.array(rows)
        self.lower = np.array(low)
        self.upper = np.array(high)

    def volatility(self, x: np.ndarray) -> float:
        """Annualised volatility of weights ``x``."""
        return float(np.sqrt(max(0.0, x @ self.cov @ x)))

    def _solve(self, lam: float) -> np.ndarray | None:
        p = (np.eye(len(self.w0)) + lam * self.cov) / (1.0 + lam)  # scaled: well conditioned
        return solve_qp(p, -self.w0 / (1.0 + lam), self.a, self.lower, self.upper)

    def closest(self, vol_target: float) -> np.ndarray | None:
        """Weights closest to today's that satisfy the constraints with volatility <=
        ``vol_target``; None if none is found."""
        x = self._solve(0.0)
        if x is None or self.volatility(x) <= vol_target:
            return x
        best = self._solve(_LAMBDA_MAX)
        if best is None or self.volatility(best) > vol_target:
            return None
        lo, hi = -4.0, np.log10(_LAMBDA_MAX)  # bisect on log10(lam)
        for _ in range(_LAMBDA_STEPS):
            mid = (lo + hi) / 2
            trial = self._solve(10.0**mid)
            if trial is not None and self.volatility(trial) <= vol_target:
                best, hi = trial, mid
            else:
                lo = mid
        return best
