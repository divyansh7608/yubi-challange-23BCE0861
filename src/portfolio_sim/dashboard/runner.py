"""Turn the Run Setup form into :class:`RunSettings` and run it (no Streamlit import).

The dashboard has no business logic: it saves uploaded files, writes a copy of the simulation
config with the user's edited compliance limits, and calls :func:`run_simulation` with a progress
callback. Every input is validated by the same code the CLI uses (:func:`prepare`), so a bad file
gives the same error list as ``python -m portfolio_sim run --clients bad.yaml``.
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from portfolio_sim.backends.llm_config import DEFAULT_API_KEY, LLMEndpoint, llm_config_from_mapping
from portfolio_sim.backends.llm_transport import HttpTransport, Transport
from portfolio_sim.clients.user_file import ClientsFileError
from portfolio_sim.config_io import load_yaml
from portfolio_sim.orchestrator import InputError, RunResult, prepare, run_simulation
from portfolio_sim.sim.settings import RunSettings

INPUTS_DIR = "dashboard_inputs"
"""Uploaded files and edited configs are saved under ``<out>/dashboard_inputs/``."""

COMPLIANCE_LIMITS: tuple[tuple[str, str], ...] = (
    ("adv_max_fraction", "H7: max share of an instrument's average daily volume"),
    ("reserve_horizon_days", "H5: cash reserve for withdrawals due within N days"),
    ("cure_window_days", "K: trading days to cure a passive breach"),
    ("price_buffer", "Cash projection price buffer"),
)
"""``compliance:`` keys the Run Setup page lets the user edit."""

PROFILE_LIMITS: tuple[tuple[str, str], ...] = (
    ("max_issuer_weight", "B1 max single issuer"),
    ("max_sector_weight", "B2 max sector"),
    ("max_portfolio_volatility", "B4 volatility ceiling"),
    ("max_monthly_turnover", "B5 monthly turnover cap"),
)
"""Per-profile IPS limits (``clients.profiles.<p>.ips``) the user may edit."""


class LLMChoice(BaseModel):
    """Endpoint of a live ``llm`` run chosen in the dashboard."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    api_key: str = DEFAULT_API_KEY


class FormProblem(Exception):
    """The form's inputs are invalid; ``problems`` lists every one of them."""

    def __init__(self, title: str, problems: list[str]) -> None:
        super().__init__(title)
        self.title = title
        self.problems = problems


def save_upload(out: Path, name: str, data: bytes) -> Path:
    """Store an uploaded file under ``<out>/dashboard_inputs/`` (content-addressed name)."""
    digest = hashlib.sha256(data).hexdigest()[:12]
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in Path(name).name)
    path = Path(out) / INPUTS_DIR / f"{digest}_{safe}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def editable_limits(config: Path) -> dict[str, Any]:
    """Current values of the editable limits: ``{"compliance": {...}, "profiles": {p: {...}}}``."""
    data = load_yaml(config)
    return {
        "compliance": {k: data["compliance"][k] for k, _ in COMPLIANCE_LIMITS},
        "profiles": {p: {k: spec["ips"][k] for k, _ in PROFILE_LIMITS}
                     for p, spec in data["clients"]["profiles"].items()},
    }


def config_with_limits(config: Path, limits: Mapping[str, Any], out: Path) -> Path:
    """``config`` unchanged if ``limits`` equal its values; else a copy with them, saved under
    ``<out>/dashboard_inputs/`` (the run id hashes file content, so the copy gets its own id)."""
    if dict(limits) == editable_limits(config):
        return config
    data = copy.deepcopy(load_yaml(config))
    data["compliance"].update(limits.get("compliance", {}))
    for profile, values in limits.get("profiles", {}).items():
        data["clients"]["profiles"][profile]["ips"].update(values)
    text = yaml.safe_dump(data, sort_keys=False).encode()
    return save_upload(out, "simulation_edited.yaml", text)


def validate(settings: RunSettings, llm: LLMChoice | None = None) -> RunSettings:
    """Build the run's world exactly as a run would (no simulation days). Raises
    :class:`FormProblem` listing every problem; returns the resolved settings."""
    settings = _with_model(settings, llm)
    try:
        resolved, _ = prepare(settings, _transport(settings, llm))
    except ClientsFileError as exc:
        raise FormProblem(f"Invalid clients file {exc.path}", list(exc.problems)) from exc
    except InputError as exc:
        raise FormProblem("Invalid input", [str(exc)]) from exc
    return resolved


def _with_model(settings: RunSettings, llm: LLMChoice | None) -> RunSettings:
    if settings.backend == "llm" and llm is not None:
        return settings.model_copy(update={"llm_model": llm.model})
    return settings


def _transport(settings: RunSettings, llm: LLMChoice | None) -> Transport | None:
    if settings.backend != "llm" or llm is None:
        return None
    timeout = llm_config_from_mapping(load_yaml(settings.config)).timeout_seconds
    endpoint = LLMEndpoint(base_url=llm.base_url, api_key=llm.api_key, model=llm.model)
    return HttpTransport(endpoint, timeout)


def run(settings: RunSettings, progress: Callable[[int, int], None] | None = None,
        llm: LLMChoice | None = None) -> RunResult:
    """Run the simulation (same entry point as the CLI). Raises :class:`FormProblem` for
    invalid inputs."""
    settings = _with_model(settings, llm)
    try:
        return run_simulation(settings, progress, transport=_transport(settings, llm))
    except ClientsFileError as exc:
        raise FormProblem(f"Invalid clients file {exc.path}", list(exc.problems)) from exc
    except InputError as exc:
        raise FormProblem("Invalid input", [str(exc)]) from exc
