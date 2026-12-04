"""Pluggable decision backends and the runner every agent uses to call one.

Contract (shared by RuleBasedBackend now and the Phase 10 LLM / Replay / Adversarial backends):

* An agent builds a typed **request** (a subclass of :class:`AgentRequest`). The request class
  declares its ``task`` name and its ``response_model`` (a Pydantic model), and knows its own safe
  ``default_response()`` ("hold" / "no change").
* A :class:`DecisionBackend` has one method, ``decide(request) -> object``. It may return a model
  instance, a dict or a JSON string. That is all an LLM backend needs (prompt = task + request JSON,
  output schema = ``response_model.model_json_schema()``) and all a replay cache needs (key = hash of
  task + canonical request JSON).
* Agents never call a backend directly; they call :meth:`DecisionRunner.run`, which validates the
  output with Pydantic (always re-validating, even a model instance) plus an optional agent-specific
  semantic ``check``. On *any* failure it logs, tries the fallback backend (the rule-based one), and
  if that fails too returns ``request.default_response()``. Bad backend output never raises.

Backends only *decide*. They never see the gate, the execution engine or the ledger, and agents
turn their answers into proposals only (see ``agents/``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import StrEnum
from typing import Annotated, ClassVar

from pydantic import BaseModel, ConfigDict, Field

_MAX_DETAIL = 500


class AgentRequest(BaseModel):
    """Base class of every agent -> backend request (immutable, unknown fields rejected)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task: ClassVar[str]
    """Stable task name (part of an LLM prompt / replay-cache key)."""
    response_model: ClassVar[type[BaseModel]]
    """The Pydantic model a backend's answer must validate against."""

    day: Annotated[int, Field(ge=0)]
    """Decision day t (the request contains data up to t only)."""

    def subject_client(self) -> str | None:
        """Client the request is about (None for firm-wide requests); used for logging."""
        return None

    def default_response(self) -> BaseModel:
        """The safe answer used when every backend fails ("hold" / "no change")."""
        raise NotImplementedError


class _Route:
    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return self.name


DECIDE = _Route("DECIDE")
DELEGATE = _Route("DELEGATE")


class DecisionBackend(ABC):
    """Something that answers agent requests. Must not have side effects outside itself."""

    name: ClassVar[str] = "backend"

    def route(self, request: AgentRequest) -> object:
        """How to answer ``request``: :data:`DECIDE` (call :meth:`decide`, the default),
        :data:`DELEGATE` (outside this backend's call budget: the runner uses the fallback, which
        is *not* a failure), or a ready answer carried over from an earlier decision."""
        return DECIDE

    @abstractmethod
    def decide(self, request: AgentRequest) -> object:
        """Answer ``request``: a ``request.response_model`` instance, a dict or a JSON string."""


class DecisionOutcome(StrEnum):
    """How a decision was finally obtained."""

    OK = "ok"
    """The primary backend's answer was valid and used."""
    FALLBACK = "fallback"
    """The primary failed; the fallback backend's answer was used."""
    DEFAULT = "default"
    """Every backend failed; the request's safe default was used."""
    GUARD_REJECTED = "guard_rejected"
    """A deterministic guard rejected (part of) an answer (e.g. an IPS update)."""


class DecisionRecord(BaseModel):
    """One audit-log line about an agent decision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    day: int
    task: str
    client_id: str | None
    backend: str
    outcome: DecisionOutcome
    detail: str = ""


class DecisionLog:
    """Append-only list of :class:`DecisionRecord` (one instance per simulation, no globals)."""

    def __init__(self) -> None:
        self._records: list[DecisionRecord] = []

    def append(self, record: DecisionRecord) -> None:
        """Add a record."""
        self._records.append(record)

    @property
    def records(self) -> tuple[DecisionRecord, ...]:
        """All records in order."""
        return tuple(self._records)

    def count(self, outcome: DecisionOutcome, task: str | None = None) -> int:
        """Number of records with ``outcome`` (optionally for one task)."""
        return sum(
            1 for r in self._records if r.outcome is outcome and (task is None or r.task == task)
        )


class InvalidDecision(ValueError):
    """Raised by an agent's semantic check when a schema-valid answer is unusable."""


def _detail(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= _MAX_DETAIL else text[: _MAX_DETAIL - 3] + "..."


class DecisionRunner:
    """Calls the primary backend, validates, falls back, logs. The only way agents decide."""

    def __init__(
        self,
        primary: DecisionBackend,
        log: DecisionLog,
        fallback: DecisionBackend | None = None,
    ) -> None:
        self._primary = primary
        self._fallback = fallback if fallback is not primary else None
        self._log = log

    @property
    def log(self) -> DecisionLog:
        """The decision log this runner writes to."""
        return self._log

    @property
    def primary_name(self) -> str:
        """Name of the primary backend."""
        return self._primary.name

    def run[T: BaseModel](
        self,
        request: AgentRequest,
        expected: type[T],
        check: Callable[[T], None] | None = None,
    ) -> T:
        """A validated ``expected`` answer to ``request`` (never raises for bad backend output).

        ``check`` raises (any exception) if a schema-valid answer is semantically unusable.
        """
        if request.response_model is not expected:
            raise TypeError(
                f"{type(request).__name__} answers with {request.response_model.__name__}, "
                f"not {expected.__name__}"
            )
        route = self._primary.route(request)
        if route is DELEGATE and self._fallback is not None:
            return self._delegated(request, expected, check)
        if route is not DECIDE and route is not DELEGATE:
            try:
                answer = self._validate(route, expected, check)
            except Exception:  # noqa: BLE001 - an unusable carried answer is just not used
                if self._fallback is not None:
                    return self._delegated(request, expected, check)
            else:
                self._record(request, f"{self._primary.name}:carried", DecisionOutcome.OK, "")
                return answer
        try:
            answer = self._attempt(self._primary, request, expected, check)
        except Exception as exc:  # noqa: BLE001 - any backend failure must fall back
            primary_error = _detail(exc)
        else:
            self._record(request, self._primary.name, DecisionOutcome.OK, "")
            return answer

        if self._fallback is not None:
            try:
                answer = self._attempt(self._fallback, request, expected, check)
            except Exception as exc:  # noqa: BLE001
                detail = f"primary: {primary_error} | fallback: {_detail(exc)}"
            else:
                self._record(request, self._fallback.name, DecisionOutcome.FALLBACK,
                             f"primary {self._primary.name}: {primary_error}")
                return answer
        else:
            detail = f"primary: {primary_error}"
        default = expected.model_validate(request.default_response().model_dump())
        self._record(request, "default", DecisionOutcome.DEFAULT, detail)
        return default

    def _delegated[T: BaseModel](
        self,
        request: AgentRequest,
        expected: type[T],
        check: Callable[[T], None] | None,
    ) -> T:
        """Answer with the fallback because the primary chose not to (outcome OK, not FALLBACK)."""
        assert self._fallback is not None
        try:
            answer = self._attempt(self._fallback, request, expected, check)
        except Exception as exc:  # noqa: BLE001
            default = expected.model_validate(request.default_response().model_dump())
            self._record(request, "default", DecisionOutcome.DEFAULT, _detail(exc))
            return default
        self._record(request, self._fallback.name, DecisionOutcome.OK, "")
        return answer

    @staticmethod
    def _attempt[T: BaseModel](
        backend: DecisionBackend,
        request: AgentRequest,
        expected: type[T],
        check: Callable[[T], None] | None,
    ) -> T:
        return DecisionRunner._validate(backend.decide(request), expected, check)

    @staticmethod
    def _validate[T: BaseModel](
        raw: object, expected: type[T], check: Callable[[T], None] | None
    ) -> T:
        if isinstance(raw, str | bytes):
            answer = expected.model_validate_json(raw)
        else:
            if isinstance(raw, BaseModel):
                raw = raw.model_dump()  # re-validate: never trust a backend's model instance
            answer = expected.model_validate(raw)
        if check is not None:
            check(answer)
        return answer

    def _record(self, request: AgentRequest, backend: str, outcome: DecisionOutcome,
                detail: str) -> None:
        self._log.append(DecisionRecord(
            day=request.day, task=request.task, client_id=request.subject_client(),
            backend=backend, outcome=outcome, detail=detail,
        ))
