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
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from portfolio_sim.config_io import load_yaml

Backend = Literal["rule", "llm", "replay", "adversarial"]
BACKENDS: tuple[str, ...] = ("rule", "llm", "replay", "adversarial")
AVAILABLE_BACKENDS: frozenset[str] = frozenset({"rule"})
"""Backends implemented so far (llm/replay land in Phase 10, adversarial in Phase 9)."""

RUN_ID_LENGTH = 12


class BackendUnavailable(ValueError):
    """The requested decision backend is not implemented yet."""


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
    config: Path = Path("config/simulation.yaml")
    universe: Path = Path("config/universe.yaml")
    clients: Path | None = None
    """User client file (YAML or CSV); None = generate the population from the config."""
    cadence: Annotated[int, Field(ge=1)] | None = None
    """Scheduled review every N days; None = ``orchestrator.review_every_days``."""
    out: Path = Path("reports")
    """Output root: artifacts go to ``<out>/runs/<run_id>/``, the summary to ``<out>``."""

    def resolve(self, config_data: dict[str, Any]) -> RunSettings:
        """Copy with ``seed`` / ``days`` / ``cadence`` filled from the parsed config."""
        updates: dict[str, Any] = {}
        if self.seed is None:
            updates["seed"] = int(config_data["seed"])
        if self.days is None:
            updates["days"] = int(config_data["trading_days"])
        if self.cadence is None:
            updates["cadence"] = orchestrator_config_from_mapping(config_data).review_every_days
        return self.model_copy(update=updates)

    def check_backend(self) -> None:
        """Raise :class:`BackendUnavailable` unless the backend exists in this build."""
        if self.backend not in AVAILABLE_BACKENDS:
            raise BackendUnavailable(
                f"backend {self.backend!r} is not available yet (rule is; adversarial arrives "
                "in Phase 9, llm and replay in Phase 10)"
            )

    def public_dict(self) -> dict[str, Any]:
        """Settings as JSON-ready data, without the output directory (for settings.json)."""
        data = self.model_dump(mode="json", exclude={"out"})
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
