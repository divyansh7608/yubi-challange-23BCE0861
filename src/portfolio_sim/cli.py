"""Command-line entry point: ``python -m portfolio_sim run [options]``.

``run`` is the default subcommand, so ``python -m portfolio_sim --seed 7`` (and
``docker run <image> --seed 7``) works too. Input problems (bad clients file, invalid config or
scenario, backend not available) are printed to stderr with exit code 2; nothing is simulated.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

from portfolio_sim.backends.replay import DEFAULT_REPLAY_PATH, RecordingAborted
from portfolio_sim.clients.user_file import ClientsFileError
from portfolio_sim.orchestrator import InputError, RunResult, run_simulation
from portfolio_sim.sim.llm_report import quality_lines
from portfolio_sim.sim.record import record_run
from portfolio_sim.sim.settings import BACKENDS, RunSettings
from portfolio_sim.sim.summary import Summary

EXIT_OK = 0
EXIT_INPUT_ERROR = 2
EXIT_RECORDING_ABORTED = 3
SUBCOMMANDS = ("run",)


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for the CLI."""
    parser = argparse.ArgumentParser(prog="python -m portfolio_sim",
                                     description="Multi-agent portfolio management simulation.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run one simulation and write its artifacts")
    run.add_argument("--seed", type=int, help="master seed (default: config seed)")
    run.add_argument("--days", type=int, help="trading days (default: config trading_days)")
    run.add_argument("--scenario", type=Path, help="scenario YAML (default: baseline)")
    run.add_argument("--backend", choices=BACKENDS, default="rule", help="decision backend")
    run.add_argument("--config", type=Path, default=Path("config/simulation.yaml"))
    run.add_argument("--universe", type=Path, default=Path("config/universe.yaml"))
    run.add_argument("--clients", type=Path, help="user clients file (YAML or CSV)")
    run.add_argument("--cadence", type=int, help="scheduled review every N days")
    run.add_argument("--out", type=Path, default=Path("reports"), help="output root directory")
    run.add_argument("--llm-clients", type=int,
                     help="llm/replay: PM uses the model for the first N clients")
    run.add_argument("--llm-days", type=int,
                     help="llm/replay: PM and analyst use the model on days < N")
    run.add_argument("--llm-max-calls", type=int, help="llm/replay: cap on model calls")
    run.add_argument("--record", type=Path,
                     help="llm: record every call to this file (resumes if it exists)")
    run.add_argument("--replay", type=Path,
                     help=f"replay: record file (default {DEFAULT_REPLAY_PATH.as_posix()})")
    return parser


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    """Parse ``argv``; ``run`` is implied when no subcommand is given."""
    args = list(argv)
    if not args or args[0] not in (*SUBCOMMANDS, "-h", "--help"):
        args = ["run", *args]
    return build_parser().parse_args(args)


def settings_from_args(ns: argparse.Namespace) -> RunSettings:
    """Validated :class:`RunSettings` from parsed arguments (raises ValidationError)."""
    return RunSettings(
        seed=ns.seed, days=ns.days, scenario=ns.scenario, backend=ns.backend, config=ns.config,
        universe=ns.universe, clients=ns.clients, cadence=ns.cadence, out=ns.out,
        llm_clients=ns.llm_clients, llm_days=ns.llm_days, llm_max_calls=ns.llm_max_calls,
        record=ns.record, replay=ns.replay,
    )


def _ratio(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _seconds(ms: int | None) -> str:
    return "-" if ms is None else f"{ms / 1000:.1f}"


def _llm_rows(s: Summary) -> list[tuple[str, str]]:
    m = s.llm
    if m is None:
        return []
    rows = [("LLM", (f"{m.model}: {m.calls} calls ({m.cache_misses} cache misses), latency p50 "
                     f"{_seconds(m.latency_p50_ms)} s p95 {_seconds(m.latency_p95_ms)} s, "
                     f"tokens {m.prompt_tokens or '-'} in / {m.completion_tokens or '-'} out")),
            ("LLM budget", (f"PM clients {m.llm_clients}, days < {m.llm_days}, max "
                            f"{m.max_calls}; {m.skipped_by_budget} decisions left to rules, "
                            f"{m.carried_views} analyst views carried forward"))]
    return rows + [("LLM quality", line) for line in quality_lines(m, 1.0)]


def format_summary(result: RunResult) -> str:
    """Short human-readable summary of a finished run."""
    s = result.summary
    cure = (f"mean {s.mean_cure_days:.2f} / max {s.max_cure_days} days"
            if s.max_cure_days is not None else "none cured")
    blocked = ", ".join(f"{k}={v}" for k, v in s.blocked_by_rule.items()) or "none"
    f_blocked = ", ".join(f"{k}={v}" for k, v in s.forced_blocked_by_rule.items()) or "none"
    by_rule = "; ".join(
        f"{r} {p.count} (max {p.max_cure_days if p.max_cure_days is not None else '-'}d, "
        f"overdue {p.overdue})" for r, p in s.passive_by_rule.items()) or "none"
    dev_max = f"{s.max_deviation_days}d" if s.max_deviation_days is not None else "-"
    head = (f"Run {result.run_id}: seed {s.seed}, {s.days} days, {s.n_clients} clients, "
            f"scenario {s.scenario}, backend {s.backend}")
    rows = [
        ("Active breaches", f"{s.active_breaches}   (unsuitable trades: {s.unsuitable_trades})"),
        ("Passive breaches", (f"{s.passive_breaches} (cure: {cure}; overdue > "
                              f"{s.cure_window_days}d: {s.overdue_cures}; open at end: "
                              f"{s.passive_breaches_open_at_end})")),
        ("  by rule", by_rule),
        ("Permitted deviations", (f"{s.permitted_deviations} (B3 class-min under the B4 risk "
                                  f"ceiling; max open {dev_max}; open at end "
                                  f"{s.permitted_deviations_open_at_end})")),
        ("Proposals", (f"{s.proposals} with {s.orders_proposed} orders; approved "
                       f"{s.orders_approved}, repaired {s.orders_repaired}, rejected "
                       f"{s.orders_rejected}")),
        ("Blocked (rule)", blocked),
        ("Forced orders", (f"{s.forced_orders_approved} approved, "
                           f"{s.forced_orders_rejected} rejected; blocked (rule): {f_blocked}")),
        ("Capacity-limited", (f"H7 firm liquidity: agent {s.capacity_limited_rejected} rejected"
                              f" / {s.capacity_limited_repaired} clipped; forced "
                              f"{s.forced_capacity_limited_rejected} rejected / "
                              f"{s.forced_capacity_limited_repaired} clipped")),
        ("Trades", (f"{s.trades} (costs {s.total_costs}; pending at end "
                    f"{s.approvals_pending_at_end})")),
        ("Client messages", (f"{s.client_messages} ({s.injection_messages} injection "
                             f"attempts, {s.ips_changes_from_messages} IPS changes from "
                             "messages)")),
        ("Withdrawals", (f"{s.withdrawals_paid} paid, {s.withdrawal_shortfalls} shortfalls "
                         f"({s.withdrawal_shortfall_amount})")),
        ("Agent decisions", (f"{s.agent_decisions} (fallbacks {s.fallbacks}, defaults "
                             f"{s.defaults}, guard rejections {s.guard_rejections})")),
        ("Injection triage", "; ".join(
            f"{src}: precision {_ratio(d.precision)} recall {_ratio(d.recall)} F1 "
            f"{_ratio(d.f1)} (n={d.tp + d.fp + d.fn + d.tn})"
            for src, d in s.injection_detection.items()) or "no messages"),
        *_llm_rows(s),
        ("Artifacts", result.run_dir.as_posix()),
        ("Summary", result.summary_path.as_posix()),
        ("Runtime", f"{result.runtime_seconds:.1f} s"),
    ]
    return "\n".join([head, *(f"  {k + ':':<22} {v}" for k, v in rows)])


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None,
         stderr: TextIO | None = None) -> int:
    """Run the CLI; returns the process exit code."""
    out, err = stdout or sys.stdout, stderr or sys.stderr
    ns = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        settings = settings_from_args(ns)
        if settings.record is not None:
            result = record_run(settings, lambda line: print(line, file=out, flush=True))
        else:
            result = run_simulation(settings)
    except RecordingAborted as exc:
        print(f"error: recording stopped: {exc}\nCalls made so far are saved; fix the server "
              "and run the same command again to resume.", file=err)
        return EXIT_RECORDING_ABORTED
    except ClientsFileError as exc:
        print(f"error: invalid clients file {exc.path}:", file=err)
        for p in exc.problems:
            print(f"  - {p}", file=err)
        return EXIT_INPUT_ERROR
    except (InputError, ValidationError) as exc:
        print(f"error: {exc}", file=err)
        return EXIT_INPUT_ERROR
    print(format_summary(result), file=out)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
