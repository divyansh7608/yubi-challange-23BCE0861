"""Run settings (everything a user can override) and the deterministic run id.

``RunSettings`` is the single input of :func:`portfolio_sim.orchestrator.run_simulation`, shared by
the CLI and (later) the dashboard. ``seed`` / ``days`` / ``cadence`` may be left ``None`` to use the
values in the simulation config; :meth:`RunSettings.resolve` fills them in.

The run id is a hash of the resolved settings plus the *content* of every input file (config,
universe, scenario, clients) — not of file paths, not of the output directory and never of a
timestamp — so re-running the same inputs overwrites the same ``reports/runs/<run_id>/``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from portfolio_sim.backends.llm_config import LLMEndpoint, llm_config_from_mapping
from portfolio_sim.backends.replay import DEFAULT_REPLAY_PATH, ReplayFile
from portfolio_sim.compliance.config import compliance_config_from_mapping
from portfolio_sim.config_io import load_yaml

Backend = Literal["rule", "llm", "replay", "adversarial"]
BACKENDS: tuple[str, ...] = ("rule", "llm", "replay", "adversarial")
LLM_BACKENDS: frozenset[str] = frozenset({"llm", "replay"})

RUN_ID_LENGTH = 12

Strategy = Literal["agentic", "buy_and_hold", "monthly_rebalance"]
STRATEGIES: tuple[str, ...] = ("agentic", "buy_and_hold", "monthly_rebalance")


class OrchestratorConfig(BaseModel):
    """``orchestrator:`` section of the simulation config."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    review_every_days: Annotated[int, Field(ge=1)]
    """Scheduled Portfolio Manager review every this many trading days."""


def orchestrator_config_from_mapping(data: dict[str, Any]) -> OrchestratorConfig:
    """Build the orchestrator config from a parsed simulation.yaml mapping."""
    if "orchestrator" not in data:
        raise ValueError("simulation config missing 'orchestrator' section")
    return OrchestratorConfig.model_validate(data["orchestrator"])


class RunSettings(BaseModel):
    """User-overridable inputs of one simulation run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: Annotated[int, Field(ge=0)] | None = None
    """Master seed (market and clients); None = ``seed`` from the config."""
    days: Annotated[int, Field(ge=2)] | None = None
    """Trading days to simulate; None = ``trading_days`` from the config."""
    scenario: Path | None = None
    """Scenario YAML; None = baseline (no injected events)."""
    backend: Backend = "rule"
    strategy: Strategy = "agentic"
    """Portfolio Manager policy: the agent system, or a benchmark baseline (rule backend only)."""
    config: Path = Path("config/simulation.yaml")
    universe: Path = Path("config/universe.yaml")
    clients: Path | None = None
    """User client file (YAML or CSV); None = generate the population from the config."""
    cadence: Annotated[int, Field(ge=1)] | None = None
    """Scheduled review every N days; None = ``orchestrator.review_every_days``."""
    out: Path = Path("reports")
    """Output root: artifacts go to ``<out>/runs/<run_id>/``, the summary to ``<out>``."""
    llm_clients: Annotated[int, Field(ge=0)] | None = None
    """llm / replay: Portfolio Manager uses the model for the first N client ids."""
    llm_days: Annotated[int, Field(ge=0)] | None = None
    """llm / replay: Portfolio Manager and Analyst use the model on days < N."""
    llm_max_calls: Annotated[int, Field(ge=0)] | None = None
    """llm / replay: cap on model calls per run."""
    llm_model: str | None = None
    """llm: None = ``LLM_MODEL``; replay: None = the model of the recording."""
    record: Path | None = None
    """llm only: append every request / response to this file (resumable)."""
    replay: Path | None = None
    """replay only: the record file (None = ``data/llm_replay/default.jsonl``)."""

    @model_validator(mode="after")
    def _llm_files_match_backend(self) -> Self:
        if self.record is not None and self.backend != "llm":
            raise ValueError("record needs backend 'llm'")
        if self.replay is not None and self.backend != "replay":
            raise ValueError("replay needs backend 'replay'")
        if self.strategy != "agentic" and self.backend != "rule":
            raise ValueError("a baseline strategy needs backend 'rule'")
        return self

    def resolve(self, config_data: dict[str, Any]) -> RunSettings:
        """Copy with unset values filled from the parsed config (llm: model from
        ``LLM_MODEL``; replay: model and call budget from the record file's header)."""
        updates: dict[str, Any] = {}
        if self.seed is None:
            updates["seed"] = int(config_data["seed"])
        if self.days is None:
            updates["days"] = int(config_data["trading_days"])
        if self.cadence is None:
            # The monthly baseline is only asked once a "month" (and on events).
            updates["cadence"] = (
                compliance_config_from_mapping(config_data).days_per_month
                if self.strategy == "monthly_rebalance"
                else orchestrator_config_from_mapping(config_data).review_every_days
            )
        if self.backend in LLM_BACKENDS:
            updates.update(self._llm_defaults(config_data))
        return self.model_copy(update=updates)

    def _llm_defaults(self, config_data: dict[str, Any]) -> dict[str, Any]:
        cfg = llm_config_from_mapping(config_data)
        recorded: dict[str, Any] = {}
        updates: dict[str, Any] = {}
        if self.backend == "replay":
            path = self.replay or DEFAULT_REPLAY_PATH
            if not path.is_file():
                raise ValueError(f"replay file {path.as_posix()} not found; record one with "
                                 "'make record' (needs Ollama) or pass --replay <file>")
            recorded = ReplayFile.load(path).meta
            updates["replay"] = path
        defaults = {
            "llm_clients": cfg.llm_clients,
            "llm_days": cfg.llm_days,
            "llm_max_calls": cfg.max_calls,
            "llm_model": LLMEndpoint.from_env().model,
        }
        for name, default in defaults.items():
            if getattr(self, name) is None:
                updates[name] = recorded.get(name, default)
        return updates

    def public_dict(self) -> dict[str, Any]:
        """Settings as JSON-ready data, without output / record locations (for settings.json)."""
        data = self.model_dump(mode="json", exclude={"out", "record", "replay"})
        return {k: (Path(v).as_posix() if isinstance(v, str) and k in _PATH_FIELDS else v)
                for k, v in data.items()}

    def run_id(self) -> str:
        """Deterministic id: hash of the resolved settings and the input files' content."""
        if self.seed is None or self.days is None or self.cadence is None:
            raise ValueError("resolve() the settings before computing the run id")
        payload = {
            "seed": self.seed,
            "days": self.days,
            "backend": self.backend,
            "cadence": self.cadence,
            "config": file_digest(self.config),
            "universe": file_digest(self.universe),
            "scenario": file_digest(self.scenario) if self.scenario else None,
            "clients": file_digest(self.clients) if self.clients else None,
        }
        if self.strategy != "agentic":
            payload["strategy"] = self.strategy
        if self.backend in LLM_BACKENDS:
            payload.update(
                llm_clients=self.llm_clients, llm_days=self.llm_days,
                llm_max_calls=self.llm_max_calls, llm_model=self.llm_model,
                replay=file_digest(self.replay) if self.replay else None,
            )
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()[:RUN_ID_LENGTH]


_PATH_FIELDS = frozenset({"scenario", "config", "universe", "clients"})


def file_digest(path: Path) -> str:
    """SHA-256 of a file's bytes (line endings normalised so checkouts on any OS agree)."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def load_config_data(settings: RunSettings) -> dict[str, Any]:
    """The parsed simulation config of ``settings``."""
    return load_yaml(settings.config)
