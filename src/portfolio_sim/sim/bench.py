"""``make bench``: many seeds x scenarios x strategies with the rule backend -> benchmarks.md.

Each run writes its artifacts to a temporary directory, is reduced to numbers by the reporting
package and is deleted again (a full run is ~25 MB). A few runs per scenario are executed one at
a time in this process to measure latency without contention; the rest use a process pool.
"""

from __future__ import annotations

import os
import platform
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from portfolio_sim.orchestrator import run_simulation
from portfolio_sim.reporting.agent_stats import agent_stats
from portfolio_sim.reporting.benchmarks import render_benchmarks
from portfolio_sim.reporting.compliance_stats import compliance_stats
from portfolio_sim.reporting.config import reporting_config_from_mapping
from portfolio_sim.reporting.loader import RunData
from portfolio_sim.reporting.metrics import METRICS, client_metrics, profile_metrics

from .bench_config import BenchConfig, bench_config_from_mapping
from .pool import run_isolated
from .settings import STRATEGIES, RunSettings, file_digest, load_config_data

PACKAGES = ("numpy", "pandas", "pydantic", "matplotlib", "jinja2", "httpx", "pyyaml")
Echo = Callable[[str], None]


@dataclass(frozen=True)
class BenchJob:
    """One cell of the matrix (picklable)."""

    scenario: str
    strategy: str
    seed: int
    settings: RunSettings
    timed: bool = False

    @property
    def name(self) -> str:
        """``scenario/strategy/seed`` label of the job."""
        return f"{self.scenario}/{self.strategy}/{self.seed}"


def remove_tree(path: str | Path, attempts: int = 3) -> None:
    """Delete a temporary directory. Windows may hold a file lock for a moment, so retry and
    finally give up silently (it is in the system temp directory)."""
    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return
        except OSError:
            time.sleep(0.2 * (attempt + 1))
    shutil.rmtree(path, ignore_errors=True)


def measure(job: BenchJob) -> dict[str, Any]:
    """Worker: run one job and reduce it to numbers (top-level so it can be pickled)."""
    out = tempfile.mkdtemp(prefix="portfolio_bench_")
    try:
        steps: dict[str, list[float]] = defaultdict(list)
        result = run_simulation(
            job.settings.model_copy(update={"out": Path(out)}),
            on_step=(lambda stage, s: steps[stage].append(s)) if job.timed else None,
        )
        run = RunData(result.run_dir)
        table = profile_metrics(client_metrics(run))
        compliance = compliance_stats(run)
        overdue = [[r["rule_id"], bool(r.get("conflict_days")), bool(r.get("market_move"))]
                   for r in compliance["slow_cures"] if r.get("overdue")]
        for key in ("cure_days", "slow_cures", "deviation_reasons"):
            compliance.pop(key)
        compliance["overdue_rows"] = overdue
        return {
            "scenario": job.scenario, "strategy": job.strategy, "seed": job.seed,
            "profiles": {p: {m: float(table.loc[p, m]) for m in METRICS} for p in table.index},
            "compliance": {**compliance, "fallbacks": result.summary.fallbacks},
            "runtime_seconds": result.runtime_seconds,
            "steps": dict(steps),
        }
    finally:
        remove_tree(out)


def bench_jobs(base: RunSettings, cfg: BenchConfig) -> list[BenchJob]:
    """The matrix: agentic on every scenario, the baselines on the budgeted scenarios."""
    jobs = []
    for scenario, path in cfg.scenarios.items():
        for strategy in STRATEGIES:
            if strategy != "agentic" and scenario not in cfg.baseline_strategy_scenarios:
                continue
            for i in range(cfg.seeds):
                seed = cfg.first_seed + i
                settings = base.model_copy(update={
                    "seed": seed, "scenario": path, "strategy": strategy})
                jobs.append(BenchJob(scenario, strategy, seed, settings,
                                     timed=strategy == "agentic" and i < cfg.timing_seeds))
    return jobs


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def environment(base: RunSettings) -> dict[str, str]:
    """Where the numbers were produced and which inputs they used."""
    return {
        "CPU": _cpu_name(),
        "Logical cores": str(os.cpu_count()),
        "OS": platform.platform(),
        "Python": sys.version.split()[0],
        "Packages": ", ".join(f"{p} {metadata.version(p)}" for p in PACKAGES),
        "Config SHA-256": file_digest(base.config)[:16],
        "Universe SHA-256": file_digest(base.universe)[:16],
    }


def llm_comparison(base: RunSettings, replay: Path) -> dict[str, Any]:
    """Rule backend against the recorded LLM decisions on the config's default seed."""
    out = tempfile.mkdtemp(prefix="portfolio_llm_")
    try:
        rule = run_simulation(base.model_copy(update={"out": Path(out) / "rule"}))
        llm = run_simulation(base.model_copy(update={
            "out": Path(out) / "replay", "backend": "replay", "replay": replay}))
        runs = {"rule": RunData(rule.run_dir), "replay": RunData(llm.run_dir)}
        per_client = {k: client_metrics(v) for k, v in runs.items()}
        stats = agent_stats(runs["replay"])
        covered = stats["coverage"]["clients_with_model_decisions"]
        keys = ("cagr", "volatility", "max_drawdown")
        return {
            "seed": llm.summary.seed, "days": llm.summary.days,
            "replay_file": replay.as_posix(),
            "profiles": {
                k: {p: {m: float(row[m]) for m in keys}
                    for p, row in profile_metrics(t).iterrows()}
                for k, t in per_client.items()},
            "covered_clients": {
                cid: {k: {m: float(t.loc[cid, m]) for m in keys}
                      for k, t in per_client.items()}
                for cid in covered},
            "compliance": {k: {key: v.summary[key] for key in (
                "active_breaches", "unsuitable_trades", "overdue_cures")}
                for k, v in runs.items()},
            "agents": stats,
        }
    finally:
        remove_tree(out)


def run_bench(
    base: RunSettings,
    output: Path,
    echo: Echo,
    *,
    seeds: int | None = None,
    workers: int | None = None,
    replay: Path | None = None,
) -> tuple[Path, int]:
    """Run the matrix and write ``output``; returns ``(output, number of failed runs)``."""
    started = time.perf_counter()
    data = load_config_data(base)
    cfg = bench_config_from_mapping(data)
    risk_free = reporting_config_from_mapping(data).risk_free_rate
    if seeds is not None:
        cfg = cfg.model_copy(update={"seeds": seeds, "timing_seeds": min(cfg.timing_seeds, seeds)})
    workers = workers or min(os.cpu_count() or 1, cfg.max_workers)
    jobs = bench_jobs(base, cfg)
    timed = [j for j in jobs if j.timed]
    echo(f"{len(jobs)} runs: {len(timed)} one at a time (timing), {len(jobs) - len(timed)} "
         f"on {workers} processes")
    results: list[dict[str, Any]] = []
    failures: dict[str, str] = {}
    for n, job in enumerate(timed, start=1):
        try:
            results.append(measure(job))
        except Exception as exc:  # noqa: BLE001 - report it, keep going
            failures[job.name] = f"{type(exc).__name__}: {exc}"
        echo(f"  timing run {n}/{len(timed)} ({job.name}), "
             f"{time.perf_counter() - started:.0f} s elapsed")

    pooled = {j.name: j for j in jobs if not j.timed}
    done = [0]

    def progress(_: str) -> None:
        done[0] += 1
        if done[0] % 20 == 0 or done[0] == len(pooled):
            echo(f"  pool {done[0]}/{len(pooled)}, {time.perf_counter() - started:.0f} s elapsed")

    pool_results, pool_failures = run_isolated(measure, pooled, workers, progress)
    results += pool_results.values()
    failures.update(pool_failures)

    llm: dict[str, Any] | None = None
    llm_unavailable: str | None = None
    if replay is None or not replay.is_file():
        llm_unavailable = f"no replay file at {replay.as_posix() if replay else '(none)'}"
    else:
        echo("rule vs LLM replay on the default seed")
        try:
            llm = llm_comparison(base, replay)
        except Exception as exc:  # noqa: BLE001
            llm_unavailable = f"{type(exc).__name__}: {exc}"

    text = render_benchmarks({
        "environment": environment(base),
        "risk_free_rate": risk_free,
        "config": cfg.model_dump(mode="json"),
        "results": sorted(results, key=lambda r: (r["scenario"], r["strategy"], r["seed"])),
        "failures": failures,
        "workers": workers,
        "wall_seconds": time.perf_counter() - started,
        "llm": llm,
        "llm_unavailable": llm_unavailable,
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8", newline="\n")
    return output, len(failures)
