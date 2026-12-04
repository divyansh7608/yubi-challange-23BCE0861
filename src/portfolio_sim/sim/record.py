"""``--record``: plan the calls, estimate the time, record with progress, then report quality.

1. **Plan** — a dry run of the same settings where calls already in the record file are served
   and every other call is answered by the rules, counting what the model would be asked. The
   count is approximate: the model's real decisions can change later requests.
2. **Preflight** — one real call (recorded, so not wasted) checks the server and the model, and
   gives the latency used for the time estimate.
3. **Record** — progress every 10 calls; if the server fails the run stops and a re-run resumes
   from the file.
4. **Report** — five sample decisions to judge by eye, and per-agent fallback / repair rates.
"""

from __future__ import annotations

import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from portfolio_sim.backends.base import DecisionLog, DecisionOutcome
from portfolio_sim.backends.llm import DecisionSample, LLMBackend, LLMCall
from portfolio_sim.backends.llm_config import LLMEndpoint
from portfolio_sim.backends.llm_transport import (
    CACHE_MISS,
    ChatCall,
    ChatReply,
    HttpTransport,
    Transport,
    TransportError,
)
from portfolio_sim.backends.replay import (
    RecordingAborted,
    RecordingTransport,
    ReplayFile,
    ReplayTransport,
)
from portfolio_sim.orchestrator import InputError, RunResult, prepare, run_simulation

from .llm_report import percentile, quality_lines
from .settings import RunSettings
from .world import record_meta

Echo = Callable[[str], None]

PROGRESS_EVERY = 10
SAMPLE_COUNT = 5


@dataclass
class CallPlan:
    """What a recording will need."""

    planned: Counter[str]
    """Model calls not yet in the record file, per agent."""
    recorded: Counter[str]
    """Calls served from the file, per agent."""
    first: ChatCall | None
    """First missing call of the agent with the most missing calls (used for the preflight)."""


class _PlanningTransport:
    def __init__(self, path: Path) -> None:
        content = ReplayFile.load(path) if path.is_file() else ReplayFile()
        self._cache = ReplayTransport(content)
        self.planned: Counter[str] = Counter()
        self.recorded: Counter[str] = Counter()
        self.first: dict[str, ChatCall] = {}

    def send(self, call: ChatCall) -> ChatReply:
        try:
            reply = self._cache.send(call)
        except TransportError as exc:
            if exc.kind == CACHE_MISS:
                self.planned[call.task] += 1
                self.first.setdefault(call.task, call)
            raise
        self.recorded[call.task] += 1
        return reply


def plan_calls(settings: RunSettings) -> CallPlan:
    """Dry run (no model) counting the calls a recording of ``settings`` would make."""
    assert settings.record is not None
    transport = _PlanningTransport(settings.record)
    with tempfile.TemporaryDirectory() as tmp:
        dry = settings.model_copy(update={"record": None, "out": Path(tmp)})
        run_simulation(dry, transport=transport)
    top = transport.planned.most_common(1)
    return CallPlan(transport.planned, transport.recorded,
                    transport.first[top[0][0]] if top else None)


def _duration(seconds: float) -> str:
    return f"{seconds / 60:.1f} min" if seconds >= 90 else f"{seconds:.0f} s"


class _Progress:
    def __init__(self, echo: Echo, total: int) -> None:
        self.echo, self.total = echo, total
        self.started = time.perf_counter()
        self.count = 0
        self.latencies: list[int] = []
        self.backend: LLMBackend | None = None

    def __call__(self, call: LLMCall, backend: LLMBackend, log: DecisionLog) -> None:
        self.backend = backend
        self.count += 1
        if call.status != CACHE_MISS:
            self.latencies.append(call.latency_ms)
        if self.count % PROGRESS_EVERY:
            return
        p50 = percentile(self.latencies, 0.5) or 0
        self.echo(f"  call {self.count} (planned ~{self.total}), elapsed "
                  f"{_duration(time.perf_counter() - self.started)}, p50 {p50 / 1000:.1f} s, "
                  f"fallbacks {log.count(DecisionOutcome.FALLBACK)}")


def pick_samples(samples: list[DecisionSample], count: int = SAMPLE_COUNT) -> list[DecisionSample]:
    """Up to ``count`` samples, alternating between agents and spread over each agent's calls."""
    by_task: dict[str, list[DecisionSample]] = defaultdict(list)
    for s in samples:
        by_task[s.task].append(s)
    spread: dict[str, list[DecisionSample]] = {}
    for task, rows in by_task.items():
        n = min(count, len(rows))
        spread[task] = [rows[(2 * i + 1) * len(rows) // (2 * n)] for i in range(n)]
    out: list[DecisionSample] = []
    for i in range(count):
        for task in sorted(spread):
            if i < len(spread[task]) and len(out) < count:
                out.append(spread[task][i])
    return out


def record_run(settings: RunSettings, echo: Echo, transport: Transport | None = None) -> RunResult:
    """Record ``settings`` (backend llm, ``record`` set), reporting along the way.

    ``transport`` replaces the HTTP call (tests). Raises
    :class:`~portfolio_sim.orchestrator.InputError` if the preflight call fails and
    :class:`~portfolio_sim.backends.replay.RecordingAborted` if the server fails later.
    """
    resolved, world = prepare(settings, transport)  # validates every input first
    assert resolved.record is not None and world.llm_config is not None
    path = resolved.record
    endpoint = LLMEndpoint.from_env()
    inner = transport or HttpTransport(endpoint, world.llm_config.timeout_seconds)
    echo(f"Recording {resolved.llm_model} at {endpoint.base_url} into {path.as_posix()}")
    echo(f"Budget: PM clients {resolved.llm_clients}, days < {resolved.llm_days}, "
         f"max calls {resolved.llm_max_calls}. Planning (dry run, no model)...")
    plan = plan_calls(resolved)
    for task in sorted(set(plan.planned) | set(plan.recorded)):
        echo(f"  {task:<18} {plan.planned[task]:>4} calls to make, "
             f"{plan.recorded[task]:>4} already recorded")
    total = sum(plan.planned.values())
    if plan.first is None:
        echo("Everything planned is already recorded.")
    else:
        recorder = RecordingTransport(inner, path, record_meta(resolved))
        try:
            latency = recorder.send(plan.first).latency_ms / 1000
        except RecordingAborted as exc:
            raise InputError(
                f"preflight call failed: {exc}. Is Ollama running and the model pulled "
                f"(ollama pull {resolved.llm_model})?") from exc
        except TransportError as exc:
            latency = exc.latency_ms / 1000
        echo(f"Estimate: ~{total} calls x {latency:.1f} s (one preflight {plan.first.task} "
             f"call, may include model loading) = ~{_duration(total * latency)}, plus repair "
             "retries. Rough: prompt sizes differ between agents. Safe to interrupt; re-run "
             "to resume.")
    progress = _Progress(echo, total + sum(plan.recorded.values()))
    result = run_simulation(resolved, transport=transport, on_llm_call=progress)
    echo(f"Recording finished in {_duration(time.perf_counter() - progress.started)}.")
    if progress.backend is not None:
        echo("\nSample decisions (check the model's quality by eye):")
        for s in pick_samples(progress.backend.samples):
            echo(f"  [{s.task} day {s.day} {s.client_id or 'firm'}] {s.summary}")
            echo(f"      reasoning: {s.reasoning or '-'}")
            echo(f"      outcome:   {s.outcome}")
    if result.summary.llm is not None:
        echo(f"\nModel quality ({result.summary.llm.model}):")
        for line in quality_lines(result.summary.llm, world.llm_config.fallback_warn_rate):
            echo("  " + line)
        echo("")
    return result
