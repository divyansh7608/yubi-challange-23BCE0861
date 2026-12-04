"""LLMBackend: agent decisions from an OpenAI-compatible chat model (default: local Ollama).

For each request the model is given the agent's template (response schema embedded) and a compact
view of the request. The answer is validated with the agent's Pydantic response model. Invalid
JSON, a schema violation, a timeout or a server error gets **one** repair retry; after that the
backend raises, and the :class:`~portfolio_sim.backends.base.DecisionRunner` falls back to the
rule-based answer and logs it. Every attempt is kept in :attr:`LLMBackend.calls` (with the raw
text) for ``llm_calls.jsonl``.

**Call budget** (:class:`Budget`): Portfolio Manager only for the first ``clients`` ids and days
below ``days``; Market Analyst only below ``days`` and only on decision points (scheduled review
day, or the rule-based regime estimate changed) — in between, its last view is carried forward, so
mixing rule and LLM views cannot create artificial regime-change triggers; Client Relations for
every client's events; and never more than ``max_calls`` calls. Anything outside the budget is
answered by the rule-based backend and is not counted as a failure.

The LLM only *proposes*: nothing here reaches the gate, the execution engine or the ledger.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import ClassVar

from pydantic import BaseModel, ValidationError

from portfolio_sim.agents.config import AnalystConfig
from portfolio_sim.agents.schemas import (
    AnalystRequest,
    ClientRelationsRequest,
    MarketView,
    PMRequest,
)
from portfolio_sim.backends.base import DECIDE, DELEGATE, AgentRequest, DecisionBackend
from portfolio_sim.backends.heuristics.analyst import estimate_regime
from portfolio_sim.backends.llm_prompts import build_messages, cache_key, repair_messages
from portfolio_sim.backends.llm_transport import CACHE_MISS, ChatCall, Transport, TransportError
from portfolio_sim.canonical import jsonable
from portfolio_sim.domain import AssetClass

MAX_ATTEMPTS = 2
"""One call plus one repair retry."""
_MAX_PROBLEM = 300


class LLMError(RuntimeError):
    """The model gave no usable answer (the runner then falls back)."""


@dataclass(frozen=True)
class Budget:
    """Which requests may call the model (see module doc)."""

    clients: Collection[str]
    """Client ids whose Portfolio Manager reviews use the model."""
    days: int
    max_calls: int
    cadence: int
    """Scheduled review every N days (the analyst's decision points)."""


@dataclass(frozen=True)
class LLMCall:
    """One attempt (a line of ``llm_calls.jsonl``)."""

    day: int
    task: str
    client_id: str | None
    key: str
    attempt: int
    status: str
    """``ok``, ``invalid_json``, ``schema``, ``timeout``, ``unreachable``, ``http_error`` or
    ``cache_miss``."""
    reason: str
    raw_text: str
    latency_ms: int
    prompt_tokens: int | None
    completion_tokens: int | None


@dataclass(frozen=True)
class DecisionSample:
    """One model decision for a human to eyeball."""

    day: int
    task: str
    client_id: str | None
    summary: str
    reasoning: str
    outcome: str


def _describe(request: AgentRequest) -> str:
    match request:
        case AnalystRequest():
            eq = request.signals.get(AssetClass.EQUITY)
            return (f"equity ret {eq.ret_long:+.1%}, vol {eq.vol_short:.1%}" if eq
                    else "no equity signal")
        case ClientRelationsRequest():
            return "; ".join(
                f'{e.type}' + (f' "{e.text[:70]}"' if e.type == "client_message" else "")
                for e in request.events)
        case PMRequest():
            cash = float(request.cash) / float(request.total_value or 1)
            return f"{request.risk_profile.value}, {request.trigger}, cash {cash:.0%}"
    return request.task


def _answer_text(answer: BaseModel) -> str:
    data = answer.model_dump(mode="json")
    if "regime" in data:
        return f"regime {data['regime']}, tilts {data['tilts']}"
    if "action" in data:
        return f"{data['action']}, {len(data['target_weights'])} target weights"
    intents = [t["intent"] for t in data.get("triage", ())]
    return (f"{len(data.get('ips_updates', ()))} updates, "
            f"{len(data.get('withdrawals', ()))} withdrawals, triage {intents}")


class LLMBackend(DecisionBackend):
    """Decisions from a chat model through any :class:`~.llm_transport.Transport`."""

    name: ClassVar[str] = "llm"

    def __init__(
        self,
        transport: Transport,
        model: str,
        budget: Budget,
        analyst_config: AnalystConfig,
        max_output_tokens: int,
    ) -> None:
        self._transport = transport
        self.model = model
        self.budget = budget
        self._analyst_cfg = analyst_config
        self._max_tokens = max_output_tokens
        self.calls: list[LLMCall] = []
        self.samples: list[DecisionSample] = []
        self.skipped_by_budget = 0
        self.carried_views = 0
        self.repaired: dict[str, int] = {}
        """Decisions per task that needed the repair retry."""
        self.on_attempt: Callable[[LLMCall], None] | None = None
        self._last_view: MarketView | None = None
        self._last_regime: str | None = None

    # --- budget -------------------------------------------------------------------------------

    def route(self, request: AgentRequest) -> object:
        """Call the model, carry the analyst's view forward, or leave it to the rules."""
        if isinstance(request, AnalystRequest):
            decision_point = self._decision_point(request)
            if request.day >= self.budget.days:
                return self._skip()
            if not decision_point:
                if self._last_view is None:
                    return self._skip()
                self.carried_views += 1
                return self._last_view.model_copy(update={"day": request.day})
        elif isinstance(request, PMRequest) and (
            request.day >= self.budget.days or request.client_id not in self.budget.clients
        ):
            return self._skip()
        if len(self.calls) >= self.budget.max_calls:
            return self._skip()
        return DECIDE

    def _skip(self) -> object:
        self.skipped_by_budget += 1
        return DELEGATE

    def _decision_point(self, request: AnalystRequest) -> bool:
        """Scheduled review day, or the rule-based regime estimate changed since yesterday."""
        equity = request.signals.get(AssetClass.EQUITY)
        regime = (estimate_regime(equity.vol_short, equity.drawdown, self._analyst_cfg)
                  if equity is not None else None)
        changed = self._last_regime is not None and regime != self._last_regime
        self._last_regime = regime
        return changed or request.day % self.budget.cadence == 0

    # --- the call -----------------------------------------------------------------------------

    def decide(self, request: AgentRequest) -> BaseModel:
        """The model's validated answer; raises :class:`LLMError` if there is none."""
        if isinstance(request, AnalystRequest):
            self._last_view = None  # a failed decision must not leave a stale view behind
        key = cache_key(request, self.model)
        base = build_messages(request)
        messages = base
        problem = "no attempt"
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if attempt > 1:
                if len(self.calls) >= self.budget.max_calls:
                    break
                self.repaired[request.task] = self.repaired.get(request.task, 0) + 1
            call = ChatCall(key=key, attempt=attempt, task=request.task, model=self.model,
                            messages=messages, max_tokens=self._max_tokens)
            try:
                reply = self._transport.send(call)
            except TransportError as exc:
                self._log(request, call, exc.kind, exc.detail, "", exc.latency_ms, None, None)
                problem = f"{exc.kind}: {exc.detail}"
                if exc.kind == CACHE_MISS:
                    break
                messages = base  # nothing to repair: ask the same question again
                continue
            answer, status, problem = self._parse(request, reply.text)
            self._log(request, call, status, problem, reply.text, reply.latency_ms,
                      reply.prompt_tokens, reply.completion_tokens)
            if answer is not None:
                if isinstance(answer, MarketView):
                    self._last_view = answer
                self._sample(request, _answer_text(answer), getattr(answer, "reasoning", ""),
                             "valid" if attempt == 1 else "valid after repair")
                return answer
            problem = f"{status}: {problem}"
            messages = repair_messages(base, reply.text, problem)
        self._sample(request, "no usable answer", "", f"rule fallback ({problem[:120]})")
        raise LLMError(problem[:_MAX_PROBLEM])

    @staticmethod
    def _parse(request: AgentRequest, text: str) -> tuple[BaseModel | None, str, str]:
        """``(answer or None, status, problem)`` for the model's raw text."""
        try:
            answer = request.response_model.model_validate_json(text)
        except ValidationError as exc:
            errors = exc.errors()
            kind = ("invalid_json" if any(e["type"] == "json_invalid" for e in errors)
                    else "schema")
            problem = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}"
                for e in errors[:4])
            return None, kind, problem[:_MAX_PROBLEM]
        if isinstance(answer, MarketView):
            # "day" is bookkeeping the model merely echoes; the request's day is authoritative.
            answer = answer.model_copy(update={"day": request.day})
        return answer, "ok", ""

    def _log(self, request: AgentRequest, call: ChatCall, status: str, reason: str, raw: str,
             latency_ms: int, prompt_tokens: int | None, completion_tokens: int | None) -> None:
        record = LLMCall(
            day=request.day, task=request.task, client_id=request.subject_client(), key=call.key,
            attempt=call.attempt, status=status, reason=reason[:_MAX_PROBLEM], raw_text=raw,
            latency_ms=latency_ms, prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        self.calls.append(record)
        if self.on_attempt is not None:
            self.on_attempt(record)

    def _sample(self, request: AgentRequest, answer: str, reasoning: str, outcome: str) -> None:
        self.samples.append(DecisionSample(
            day=request.day, task=request.task, client_id=request.subject_client(),
            summary=f"{_describe(request)} -> {answer}", reasoning=reasoning, outcome=outcome))

    def call_rows(self) -> list[object]:
        """JSON-ready rows for ``llm_calls.jsonl``."""
        return [jsonable(vars(c)) for c in self.calls]


class ReplayBackend(LLMBackend):
    """The same backend fed from a record file: offline, deterministic. A request with no
    recording falls back to the rules (logged as ``cache_miss``)."""

    name: ClassVar[str] = "replay"
