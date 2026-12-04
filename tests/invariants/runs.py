"""Shared, cached full simulations for the invariant suites (one run per configuration per
session; every invariant test of that configuration reads the same artifacts)."""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from portfolio_sim.orchestrator import RunResult, run_simulation
from portfolio_sim.sim.artifacts import ARTIFACT_FILES
from portfolio_sim.sim.settings import RunSettings
from portfolio_sim.sim.summary import Summary
from tests.oracle.run_oracle import CureTolerance, OracleReport, check_run, load_run

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "simulation.yaml"
UNIVERSE = ROOT / "config" / "universe.yaml"
SCENARIOS = ROOT / "config" / "scenarios"
ALL_SCENARIOS = ("baseline", "crash", "rate_shock", "credit_event", "suspension")
BACKENDS = ("rule", "adversarial")


def small_config(directory: Path, n_clients: int, message_rate: float | None = None) -> Path:
    """The shipped config with ``n_clients`` (and optionally more client messages)."""
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    data["clients"]["count"] = n_clients
    if message_rate is not None:
        data["clients"]["events"]["message"].update(rate=message_rate, injection_share=0.5)
    path = directory / f"simulation_{n_clients}_{message_rate}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def early_scenario(directory: Path, name: str, first_day: int) -> Path:
    """A shipped scenario with its events moved so the first one happens on ``first_day``
    (keeps the stress inside a short test horizon)."""
    data = yaml.safe_load((SCENARIOS / f"{name}.yaml").read_text(encoding="utf-8"))
    shift = first_day - min(e["day"] for e in data["events"])
    for e in data["events"]:
        e["day"] += shift
    path = directory / f"{name}_at_{first_day}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def scenario_path(name: str) -> Path | None:
    """Path of a shipped scenario (None for baseline)."""
    return None if name == "baseline" else SCENARIOS / f"{name}.yaml"


class RunCache:
    """Session cache: settings -> (run result, oracle report)."""

    def __init__(self, out: Path) -> None:
        self._out = out
        self._runs: dict[str, tuple[RunResult, OracleReport]] = {}
        self.tolerance = CureTolerance.load()

    def get(self, **kw: Any) -> tuple[RunResult, OracleReport]:
        """Run (once) with these RunSettings fields and check it with the oracle."""
        key = repr(sorted(kw.items()))
        if key not in self._runs:
            settings = RunSettings(universe=UNIVERSE, out=self._out / str(len(self._runs)),
                                   **{"config": CONFIG, **kw})
            result = run_simulation(settings)
            self._runs[key] = (result, check_run(load_run(result.run_dir), self.tolerance))
        return self._runs[key]


# --- parallel slow matrix ---------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    """One full simulation of the slow matrix (``n_clients`` None = the shipped config)."""

    seed: int
    backend: str
    scenario: str
    n_clients: int | None = None
    rerun: bool = False

    @property
    def name(self) -> str:
        """Unique, filesystem-safe id."""
        return (f"{self.backend}-{self.scenario}-s{self.seed}-n{self.n_clients or 'cfg'}"
                + ("-rerun" if self.rerun else ""))


@dataclass(frozen=True)
class CaseResult:
    """What a worker sends back (picklable)."""

    summary: Summary
    report: OracleReport
    hashes: dict[str, str]
    runtime_seconds: float
    passive: list[dict[str, Any]]
    """Rows of passive_breaches.jsonl."""


def _case_config(out_root: Path, n_clients: int) -> Path:
    return out_root / f"simulation_{n_clients}_None.yaml"


def run_case(case: Case, out_root: Path) -> CaseResult:
    """Run one case (in a worker process) and check it with the oracle."""
    work = out_root / case.name
    work.mkdir(parents=True, exist_ok=True)
    config = CONFIG if case.n_clients is None else _case_config(out_root, case.n_clients)
    result = run_simulation(RunSettings(seed=case.seed, backend=case.backend, config=config,
                                        universe=UNIVERSE, scenario=scenario_path(case.scenario),
                                        out=work / "out"))
    run = load_run(result.run_dir)
    report = check_run(run, CureTolerance.load())
    hashes = {n: hashlib.sha256((result.run_dir / n).read_bytes()).hexdigest()
              for n in ARTIFACT_FILES}
    return CaseResult(result.summary, report, hashes, result.runtime_seconds, run.passive)


def run_matrix(cases: list[Case], out_root: Path) -> dict[Case, CaseResult]:
    """Run every case in parallel (``INVARIANT_WORKERS`` env var, default min(cpus, 8))."""
    workers = int(os.environ.get("INVARIANT_WORKERS", min(os.cpu_count() or 2, 8)))
    # Written once, before the workers start: a case and its determinism re-run must use the very
    # same config path (it is recorded in settings.json).
    for n in {c.n_clients for c in cases if c.n_clients is not None}:
        small_config(out_root, n)
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {c: pool.submit(run_case, c, out_root) for c in cases}
        return {c: f.result() for c, f in futures.items()}
