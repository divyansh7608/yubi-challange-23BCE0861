"""Performance metric formulas on hand-computed cases (including the cash-flow sign)."""

from __future__ import annotations

import math
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from portfolio_sim.execution import Ledger
from portfolio_sim.reporting.benchmarks import _overdue
from portfolio_sim.reporting.metrics import (
    cagr,
    daily_returns,
    external_flows,
    max_drawdown,
    sharpe,
    sortino,
    turnover,
    volatility,
)
from portfolio_sim.reporting.stats import mean_ci, percentile, t_critical

DPY = 252


def ledger_frame(ledger: Ledger) -> pd.DataFrame:
    """The rows as ledger.csv holds them."""
    return pd.DataFrame([
        {"client_id": e.client_id, "day": e.day, "type": e.type.value,
         "cash_delta": float(e.cash_delta)} for e in ledger.entries()
    ])


def test_deposit_and_withdrawal_are_not_returns() -> None:
    """Value 1000 -> +500 deposit, 10% gain -> 400 withdrawn, 10% gain.

    Day 1: (1600 - 500) / 1000 - 1 = 10%.  Day 2: (1360 + 400) / 1600 - 1 = 10%.
    A flipped sign would give +110% and -40% instead."""
    ledger = Ledger()
    ledger.deposit("C1", 0, Decimal(1000))
    ledger.deposit("C1", 1, Decimal(500))
    ledger.withdraw("C1", 2, Decimal(400))
    flows = external_flows(ledger_frame(ledger)).set_index("day")["cash_delta"]
    assert flows.to_dict() == {0: 1000.0, 1: 500.0, 2: -400.0}
    r = daily_returns(np.array([1000.0, 1600.0, 1360.0]), flows.to_numpy())
    assert r == pytest.approx([0.10, 0.10])


def test_trades_and_costs_are_not_external_flows() -> None:
    frame = pd.DataFrame([
        {"client_id": "C1", "day": 1, "type": t, "cash_delta": v}
        for t, v in (("buy", -100.0), ("sell", 50.0), ("cost", -1.0), ("deposit", 7.0))
    ])
    assert external_flows(frame)["cash_delta"].tolist() == [7.0]


def test_zero_previous_value_gives_zero_return() -> None:
    assert daily_returns(np.array([0.0, 100.0]), np.array([0.0, 100.0])) == pytest.approx([0.0])


def test_cagr_volatility_drawdown() -> None:
    r = np.array([0.10, -0.20, 0.05])
    growth = 1.10 * 0.80 * 1.05
    assert cagr(r, DPY) == pytest.approx(growth ** (DPY / 3) - 1)
    assert cagr(np.full(DPY, 0.0004), DPY) == pytest.approx(1.0004**DPY - 1)
    mean = (0.10 - 0.20 + 0.05) / 3
    var = ((0.10 - mean) ** 2 + (-0.20 - mean) ** 2 + (0.05 - mean) ** 2) / 2
    assert volatility(r, DPY) == pytest.approx(math.sqrt(var * DPY))
    assert max_drawdown(r) == pytest.approx(-0.20)  # peak 1.10 -> 0.88
    assert max_drawdown(np.array([-0.5, 1.0])) == pytest.approx(-0.5)  # from the starting 1
    assert max_drawdown(np.array([0.1, 0.1])) == 0.0


def test_sharpe_and_sortino_by_hand() -> None:
    r = np.array([0.02, -0.01, 0.03, -0.02])
    rf = 0.065
    daily_rf = 1.065 ** (1 / DPY) - 1
    ex = [x - daily_rf for x in r]
    mean = sum(ex) / 4
    std = math.sqrt(sum((x - mean) ** 2 for x in ex) / 3)
    down = math.sqrt(sum(min(x, 0) ** 2 for x in ex) / 4)
    assert sharpe(r, rf, DPY) == pytest.approx(mean / std * math.sqrt(DPY))
    assert sortino(r, rf, DPY) == pytest.approx(mean / down * math.sqrt(DPY))


def test_undefined_ratios_are_none_not_huge() -> None:
    flat = np.full(10, 0.001)
    assert sharpe(flat, 0.0, DPY) is None
    assert sortino(flat, 0.0, DPY) is None  # never below the risk-free rate
    assert sharpe(flat[:1], 0.0, DPY) is None and volatility(flat[:1], DPY) is None
    assert cagr(flat[:0], DPY) is None


def test_turnover_is_sec_definition_annualised() -> None:
    # min(300, 100) / 1000 = 10% over half a year -> 20% a year
    assert turnover(300.0, 100.0, 1000.0, 126, DPY) == pytest.approx(0.20)
    assert turnover(5000.0, 0.0, 1000.0, 126, DPY) == 0.0  # onboarding buys are not turnover
    assert turnover(1.0, 1.0, 0.0, 126, DPY) is None


def test_confidence_interval_by_hand() -> None:
    mean, half, n = mean_ci([1.0, 2.0, 3.0, None])
    assert (mean, n) == (2.0, 3)
    assert half == pytest.approx(4.303 * 1.0 / math.sqrt(3))  # s = 1, t(2) = 4.303
    assert mean_ci([5.0]) == (5.0, None, 1) and mean_ci([]) == (None, None, 0)
    assert t_critical(19) == 2.093 and t_critical(1000) == 1.96


def test_percentile_nearest_rank() -> None:
    values = list(range(1, 101))
    assert [percentile(values, q) for q in (0.5, 0.95, 0.99, 1.0)] == [50, 95, 99, 100]
    assert percentile([], 0.5) is None


def test_overdue_cures_are_stated_not_hidden() -> None:
    clean = {"compliance": {"overdue_rows": []}}
    late = {"compliance": {"overdue_rows": [
        ["H1", False, False], ["B4", True, False], ["B4", True, False], ["B3", False, True]]}}
    assert "Every passive breach" in "\n".join(_overdue([clean]))
    text = "\n".join(_overdue([clean, late]))
    assert "1 of 2 runs" in text
    assert "| B4 | 0 | 2 | 0 |" in text and "| H1 | 0 | 0 | 1 |" in text
    assert "| B3 | 1 | 0 | 0 |" in text
