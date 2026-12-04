"""Performance metrics: pure formulas, then per-client and per-profile tables of a run.

Returns are daily **time-weighted** returns, net of trading costs::

    r_t = (V_t - F_t) / V_{t-1} - 1

where ``V_t`` is the account value at the close of day t and ``F_t`` the net external cash flow of
day t, the sum of the ledger's ``cash_delta`` over deposit (positive) and withdrawal (negative)
entries. A deposit is therefore not counted as profit, nor a withdrawal as a loss.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .loader import RunData

FLOW_TYPES = ("deposit", "withdrawal")
_ZERO_STD = 1e-12

METRICS: tuple[str, ...] = (
    "cagr", "volatility", "sharpe", "sortino", "max_drawdown", "turnover", "cost_rate",
)
"""Per-account metrics (all annualised except ``max_drawdown``)."""


def daily_returns(values: np.ndarray, flows: np.ndarray) -> np.ndarray:
    """Time-weighted returns for days 1.. (0 where the previous value is not positive)."""
    v, f = np.asarray(values, dtype=float), np.asarray(flows, dtype=float)
    prev = v[:-1]
    out = np.zeros(len(prev))
    ok = prev > 0
    out[ok] = (v[1:][ok] - f[1:][ok]) / prev[ok] - 1.0
    return out


def cagr(returns: np.ndarray, days_per_year: int) -> float | None:
    """Annualised compound growth rate of the return series."""
    if len(returns) == 0:
        return None
    growth = float(np.prod(1.0 + returns))
    return growth ** (days_per_year / len(returns)) - 1.0 if growth > 0 else -1.0


def volatility(returns: np.ndarray, days_per_year: int) -> float | None:
    """Annualised sample standard deviation."""
    if len(returns) < 2:
        return None
    return float(np.std(returns, ddof=1)) * math.sqrt(days_per_year)


def _excess(returns: np.ndarray, risk_free: float, days_per_year: int) -> np.ndarray:
    return returns - ((1.0 + risk_free) ** (1.0 / days_per_year) - 1.0)


def sharpe(returns: np.ndarray, risk_free: float, days_per_year: int) -> float | None:
    """Annualised mean excess return over its standard deviation (None if there is none)."""
    if len(returns) < 2:
        return None
    ex = _excess(returns, risk_free, days_per_year)
    std = float(np.std(ex, ddof=1))
    return float(np.mean(ex)) / std * math.sqrt(days_per_year) if std > _ZERO_STD else None


def sortino(returns: np.ndarray, risk_free: float, days_per_year: int) -> float | None:
    """Like Sharpe, divided by the downside deviation (root mean square of negative excess,
    over all days). None when no day is below the risk-free rate."""
    if len(returns) < 2:
        return None
    ex = _excess(returns, risk_free, days_per_year)
    down = math.sqrt(float(np.mean(np.minimum(ex, 0.0) ** 2)))
    return float(np.mean(ex)) / down * math.sqrt(days_per_year) if down > _ZERO_STD else None


def max_drawdown(returns: np.ndarray) -> float:
    """Worst fall from a running peak of the return index (<= 0; the index starts at 1)."""
    index = np.concatenate(([1.0], np.cumprod(1.0 + returns)))
    return float(np.min(index / np.maximum.accumulate(index) - 1.0))


def turnover(buys: float, sells: float, mean_value: float, n_days: int,
             days_per_year: int) -> float | None:
    """SEC definition, annualised: min(purchases, sales) / average net asset value."""
    if mean_value <= 0 or n_days <= 0:
        return None
    return min(buys, sells) / mean_value * days_per_year / n_days


def external_flows(ledger: pd.DataFrame) -> pd.DataFrame:
    """Net external flow per ``(client_id, day)`` from ledger rows (sign as booked)."""
    rows = ledger[ledger["type"].isin(FLOW_TYPES)]
    return rows.groupby(["client_id", "day"], as_index=False)["cash_delta"].sum()


def value_and_flow(run: RunData) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(values, flows)``: day x client_id tables."""
    values = run.daily.pivot(index="day", columns="client_id", values="total_value")
    flows = external_flows(run.ledger).pivot(
        index="day", columns="client_id", values="cash_delta")
    return values, flows.reindex(index=values.index, columns=values.columns).fillna(0.0)


def returns_table(run: RunData) -> pd.DataFrame:
    """Daily time-weighted returns, day (from 1) x client_id."""
    values, flows = value_and_flow(run)
    data = {c: daily_returns(values[c].to_numpy(), flows[c].to_numpy()) for c in values.columns}
    return pd.DataFrame(data, index=values.index[1:])


def initial_profiles(run: RunData) -> pd.Series:
    """Each client's risk profile on day 0 (profile changes do not move them between groups)."""
    first = run.daily[run.daily["day"] == run.daily["day"].min()]
    return first.set_index("client_id")["risk_profile"]


def client_metrics(run: RunData) -> pd.DataFrame:
    """One row per client: :data:`METRICS`, trades, forced trades, total costs, profile."""
    params = run.settings["reporting"]
    rf, dpy = float(params["risk_free_rate"]), int(params["trading_days_per_year"])
    values, _ = value_and_flow(run)
    returns = returns_table(run)
    trades = run.trades
    gross = trades.groupby(["client_id", "side"])["gross_amount"].sum()
    count = trades.groupby("client_id").size()
    forced = trades[trades["forced"].astype(str) == "True"].groupby("client_id").size()
    costs = -run.ledger[run.ledger["type"] == "cost"].groupby("client_id")["cash_delta"].sum()
    profiles = initial_profiles(run)
    rows = []
    for cid in values.columns:
        r = returns[cid].to_numpy()
        mean_value = float(values[cid].mean())
        cost = float(costs.get(cid, 0.0))
        rows.append({
            "client_id": cid,
            "profile": profiles[cid],
            "cagr": cagr(r, dpy),
            "volatility": volatility(r, dpy),
            "sharpe": sharpe(r, rf, dpy),
            "sortino": sortino(r, rf, dpy),
            "max_drawdown": max_drawdown(r),
            "turnover": turnover(float(gross.get((cid, "buy"), 0.0)),
                                 float(gross.get((cid, "sell"), 0.0)), mean_value, len(r), dpy),
            "cost_rate": cost / mean_value * dpy / len(r) if mean_value > 0 and len(r) else None,
            "costs": cost,
            "trades": int(count.get(cid, 0)),
            "forced_trades": int(forced.get(cid, 0)),
        })
    return pd.DataFrame(rows).set_index("client_id")


PROFILE_ORDER: tuple[str, ...] = ("conservative", "moderate", "aggressive")


def profile_metrics(clients: pd.DataFrame) -> pd.DataFrame:
    """Simple average of each metric over the clients of each profile (missing values skipped)."""
    cols = [*METRICS, "costs", "trades", "forced_trades"]
    table = clients[cols].astype(float).groupby(clients["profile"]).mean()
    table["n_clients"] = clients.groupby("profile").size()
    return table.reindex([p for p in PROFILE_ORDER if p in table.index])


def profile_index(run: RunData) -> pd.DataFrame:
    """Growth of 1 per profile: compounded average daily return of its clients."""
    returns = returns_table(run)
    profiles = initial_profiles(run)
    out = {}
    for p in PROFILE_ORDER:
        members = [c for c in returns.columns if profiles[c] == p]
        if members:
            daily = returns[members].mean(axis=1).to_numpy()
            out[p] = np.concatenate(([1.0], np.cumprod(1.0 + daily)))
    return pd.DataFrame(out, index=range(len(returns) + 1))
