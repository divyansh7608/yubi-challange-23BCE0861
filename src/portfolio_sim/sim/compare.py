"""The comparison runs of the report: baselines and stress scenarios of the same world.

Each comparison writes to ``<out>/compare/<name>/``, so the main run's artifacts and
``<out>/summary.json`` are never touched. Any failure is recorded in the manifest and the report
says "comparison unavailable"; :func:`run_comparisons` never raises.

Time budget: ``reporting.run_budget_seconds`` covers the main run plus the comparisons. When it
runs out, unfinished comparison processes are killed and listed as unavailable, so a slow machine
gets a smaller report instead of a late one. Baselines are started first.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from portfolio_sim.orchestrator import run_simulation
from portfolio_sim.reporting.config import reporting_config_from_mapping
from portfolio_sim.reporting.report import RULE_AGENTIC, SCENARIO_PREFIX

from .artifacts import write_json
from .bench_config import bench_config_from_mapping
from .pool import run_with_deadline
from .settings import RunSettings, load_config_data

COMPARE_DIR = "compare"
MANIFEST = "manifest.json"
REPORT_WORKERS = 4
"""Upper bound on processes for ``make run`` (a grader's machine may have only 2 cores)."""


def report_workers() -> int:
    """Processes used for the report's comparisons."""
    return min(os.cpu_count() or 1, REPORT_WORKERS)


def comparison_settings(main: RunSettings, config_data: dict[str, Any]) -> dict[str, RunSettings]:
    """``{name: settings}``: both baselines, plus the scenarios if the main run has none.

    All comparisons use the rule backend on the main run's seed, days and clients.
    """
    if main.strategy != "agentic":
        raise ValueError("the main run is itself a baseline strategy")
    root = main.out / COMPARE_DIR
    rule = main.model_copy(update={
        "backend": "rule", "llm_clients": None, "llm_days": None, "llm_max_calls": None,
        "llm_model": None, "record": None, "replay": None,
    })

    def at(name: str, **changes: Any) -> RunSettings:
        return rule.model_copy(update={"out": root / name, **changes})

    jobs = {
        "buy_and_hold": at("buy_and_hold", strategy="buy_and_hold"),
        # cadence None: the monthly baseline resolves to its own (monthly) review cadence
        "monthly_rebalance": at("monthly_rebalance", strategy="monthly_rebalance", cadence=None),
    }
    if main.backend != "rule":
        jobs[RULE_AGENTIC] = at(RULE_AGENTIC)
    if main.scenario is None:
        for name, path in bench_config_from_mapping(config_data).scenarios.items():
            if path is not None:
                key = SCENARIO_PREFIX + name
                jobs[key] = at(key, scenario=path)
    return jobs


def run_one(settings: RunSettings) -> str:
    """Worker: one run, returning its run directory (top-level so it can be pickled)."""
    return str(run_simulation(settings).run_dir.resolve())


def run_comparisons(
    main: RunSettings, main_run_id: str, main_seconds: float = 0.0, workers: int | None = None
) -> tuple[dict[str, Any] | None, str | None]:
    """``(manifest, unavailable_reason)``; the manifest is also written next to the runs."""
    try:
        data = load_config_data(main)
        budget = reporting_config_from_mapping(data).run_budget_seconds
        jobs = comparison_settings(main, data)
        root: Path = main.out / COMPARE_DIR
        shutil.rmtree(root, ignore_errors=True)
        runs, failures = run_with_deadline(
            run_one, jobs, workers or report_workers(), budget - main_seconds)
        manifest = {"main_run_id": main_run_id, "runs": runs, "failures": failures}
        root.mkdir(parents=True, exist_ok=True)
        write_json(root / MANIFEST, manifest)
    except Exception as exc:  # noqa: BLE001 - comparisons are optional; never break the run
        return None, f"{type(exc).__name__}: {exc}"
    return manifest, None
