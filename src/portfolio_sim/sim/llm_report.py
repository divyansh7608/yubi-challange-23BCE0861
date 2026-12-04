"""LLM usage and quality numbers of one run (per agent), from the backend and the decision log."""

from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from portfolio_sim.backends.base import DecisionLog, DecisionOutcome
from portfolio_sim.backends.llm import LLMBackend
from portfolio_sim.backends.llm_transport import CACHE_MISS

_DP = 4


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AgentQuality(_Frozen):
    """How often one agent's model answers were usable."""

    llm_decisions: int
    """Decisions the model was asked for (budget-skipped and carried ones excluded)."""
    repair_retries: int
    fallbacks: int
    """Answered by the rules after the model failed (including guard / semantic rejections)."""
    repair_rate: float
    fallback_rate: float


class LLMStats(_Frozen):
    """LLM usage of one run."""

    model: str
    llm_clients: int
    llm_days: int
    max_calls: int
    calls: int
    cache_misses: int
    skipped_by_budget: int
    carried_views: int
    latency_p50_ms: int | None
    latency_p95_ms: int | None
    prompt_tokens: int | None
    completion_tokens: int | None
    by_agent: dict[str, AgentQuality]


def percentile(values: Sequence[int], q: float) -> int | None:
    """Nearest-rank percentile (None for no values)."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def _total(values: Sequence[int | None]) -> int | None:
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def agent_quality(backend: LLMBackend, log: DecisionLog) -> dict[str, AgentQuality]:
    """Per task: model decisions, repair retries and fallbacks."""
    out: dict[str, AgentQuality] = {}
    for task in sorted({c.task for c in backend.calls}):
        ok = sum(1 for r in log.records if r.task == task and r.backend == backend.name
                 and r.outcome is DecisionOutcome.OK)
        fallbacks = (log.count(DecisionOutcome.FALLBACK, task)
                     + log.count(DecisionOutcome.DEFAULT, task))
        asked = ok + fallbacks
        repairs = backend.repaired.get(task, 0)
        out[task] = AgentQuality(
            llm_decisions=asked, repair_retries=repairs, fallbacks=fallbacks,
            repair_rate=round(repairs / asked, _DP) if asked else 0.0,
            fallback_rate=round(fallbacks / asked, _DP) if asked else 0.0,
        )
    return out


def llm_stats(backend: LLMBackend, log: DecisionLog) -> LLMStats:
    """Summarise a finished LLM / replay run."""
    answered = [c for c in backend.calls if c.status != CACHE_MISS]
    latencies = [c.latency_ms for c in answered]
    return LLMStats(
        model=backend.model,
        llm_clients=len(backend.budget.clients),
        llm_days=backend.budget.days,
        max_calls=backend.budget.max_calls,
        calls=len(backend.calls),
        cache_misses=len(backend.calls) - len(answered),
        skipped_by_budget=backend.skipped_by_budget,
        carried_views=backend.carried_views,
        latency_p50_ms=percentile(latencies, 0.5),
        latency_p95_ms=percentile(latencies, 0.95),
        prompt_tokens=_total([c.prompt_tokens for c in answered]),
        completion_tokens=_total([c.completion_tokens for c in answered]),
        by_agent=agent_quality(backend, log),
    )


def quality_lines(stats: LLMStats, warn_rate: float) -> list[str]:
    """Human-readable per-agent rates, with a warning above ``warn_rate``."""
    over = [t for t, q in stats.by_agent.items() if q.fallback_rate > warn_rate]
    lines = [
        f"{task}: {q.llm_decisions} model decisions, fallback {q.fallback_rate:.0%} "
        f"({q.fallbacks}), repair retry {q.repair_rate:.0%} ({q.repair_retries})"
        + ("  <-- above warning level" if task in over else "")
        for task, q in stats.by_agent.items()
    ]
    if over:
        lines.append(
            f"WARNING: fallback rate above {warn_rate:.0%} for {', '.join(over)}. Inspect "
            "llm_calls.jsonl and agent_decisions.jsonl, then fix the prompt (bump its version), "
            "compact the payload, or record with a larger model (LLM_MODEL=qwen2.5:7b).")
    return lines
