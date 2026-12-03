"""Shared helpers for agent / backend / risk-officer tests."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

import numpy as np

from portfolio_sim.agents import AgentsConfig, load_agents_config
from portfolio_sim.backends import AgentRequest, DecisionBackend, DecisionLog, DecisionRunner
from portfolio_sim.backends.rule_based import RuleBasedBackend
from portfolio_sim.domain import AssetClass
from portfolio_sim.market import PriceHistory
from tests.unit.client_factories import SIM_YAML
from tests.unit.market_factories import universe


@cache
def agents_cfg() -> AgentsConfig:
    """Shipped agent config (immutable, so caching is safe)."""
    return load_agents_config(SIM_YAML)


def rule_backend() -> RuleBasedBackend:
    """A RuleBasedBackend on the shipped config."""
    return RuleBasedBackend(agents_cfg())


class StubBackend(DecisionBackend):
    """Returns a fixed answer (or calls a function / raises an exception); records requests."""

    name = "stub"

    def __init__(self, answer: object | Callable[[AgentRequest], object]) -> None:
        self.answer = answer
        self.requests: list[AgentRequest] = []

    def decide(self, request: AgentRequest) -> object:
        self.requests.append(request)
        if isinstance(self.answer, BaseException):
            raise self.answer
        if callable(self.answer):
            return self.answer(request)
        return self.answer


def make_runner(
    primary: DecisionBackend | None = None,
    fallback: DecisionBackend | None | bool = True,
    log: DecisionLog | None = None,
) -> DecisionRunner:
    """Runner with ``primary`` (default rule-based) and the rule-based fallback (``True``)."""
    rb = rule_backend()
    fb: DecisionBackend | None = rb if fallback is True else (fallback or None)
    return DecisionRunner(primary or rb, log or DecisionLog(), fallback=fb)


def asset_classes() -> dict[str, AssetClass]:
    """Static asset class of each shipped instrument."""
    return {i: a.asset_class for i, a in universe().assets.items()}


def synthetic_history(
    n_days: int,
    daily_drift: dict[AssetClass, float],
    daily_vol: dict[AssetClass, float],
    seed: int = 0,
    shock: tuple[int, int, AssetClass, float] | None = None,
) -> np.ndarray:
    """Close prices ``(n_days, n_instruments)`` in universe column order.

    Each class follows its own drift / vol (common class shock, so the class index really has that
    vol). ``shock = (start, length, cls, total_return)`` spreads a crash over ``length`` days.
    """
    rng = np.random.default_rng(seed)
    ids = universe().ids
    classes = asset_classes()
    log_ret = np.zeros((n_days, len(ids)))
    for cls in AssetClass:
        cols = [j for j, i in enumerate(ids) if classes[i] is cls]
        common = rng.normal(daily_drift.get(cls, 0.0), daily_vol.get(cls, 0.0), size=n_days)
        log_ret[:, cols] = common[:, None]
    if shock is not None:
        start, length, cls, total = shock
        cols = [j for j, i in enumerate(ids) if classes[i] is cls]
        log_ret[start:start + length, cols] += np.log1p(total) / length
    log_ret[0] = 0.0
    return 100.0 * np.exp(np.cumsum(log_ret, axis=0))


def history_at(closes: np.ndarray, day: int) -> PriceHistory:
    """PriceHistory for days ``0..day`` of ``closes`` (a fresh copy, nothing later)."""
    part = np.array(closes[: day + 1], copy=True)
    part.setflags(write=False)
    return PriceHistory(day=day, instrument_ids=universe().ids, open=part, close=part)

