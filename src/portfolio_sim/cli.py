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

from portfolio_sim.clients.user_file import ClientsFileError
from portfolio_sim.orchestrator import InputError, RunResult, run_simulation
from portfolio_sim.sim.settings import BACKENDS, RunSettings

EXIT_OK = 0
EXIT_INPUT_ERROR = 2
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
    )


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
        result = run_simulation(settings)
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
