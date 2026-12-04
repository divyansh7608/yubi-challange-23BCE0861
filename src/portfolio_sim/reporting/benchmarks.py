"""Render ``benchmarks.md`` from the per-run numbers collected by ``sim.bench`` (pure text)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .metrics import PROFILE_ORDER
from .stats import mean_ci, percentile

# (metric, column title, shown as a percentage)
_COLUMNS: tuple[tuple[str, str, bool], ...] = (
    ("cagr", "CAGR %", True), ("volatility", "Vol %", True), ("sharpe", "Sharpe", False),
    ("sortino", "Sortino", False), ("max_drawdown", "Max DD %", True),
    ("turnover", "Turnover %/yr", True), ("cost_rate", "Costs %/yr", True),
)
_STRATEGIES = {"agentic": "Agentic", "buy_and_hold": "Buy-and-hold",
               "monthly_rebalance": "Monthly rebalance"}
_STAGES: tuple[tuple[str, str], ...] = (
    ("day_total", "whole day"), ("fills", "fills"), ("client_events", "client events"),
    ("monitor", "compliance monitor"), ("analyst", "market analyst"),
    ("decisions", "all reviews of a day"), ("review", "one account review (PM, risk, gate)"),
)


def _ci(values: Sequence[float | None], percent: bool) -> str:
    mean, half, _ = mean_ci(values)
    if mean is None:
        return "-"
    scale = 100.0 if percent else 1.0
    text = f"{mean * scale:.2f}"
    return text if half is None else f"{text} ± {half * scale:.2f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(str(c) for c in row) + " |" for row in rows), ""]


def _by_cell(results: Sequence[Mapping[str, Any]]
             ) -> dict[tuple[str, str], dict[int, Mapping[str, Any]]]:
    cells: dict[tuple[str, str], dict[int, Mapping[str, Any]]] = {}
    for r in results:
        cells.setdefault((r["scenario"], r["strategy"]), {})[r["seed"]] = r
    return cells


def _performance(scenarios: Sequence[str], cells: Mapping) -> list[str]:
    lines = ["## Performance by profile (mean ± 95% CI across seeds)", ""]
    for scenario in scenarios:
        rows = []
        for profile in PROFILE_ORDER:
            for strategy, label in _STRATEGIES.items():
                values = [r["profiles"][profile]
                          for r in cells.get((scenario, strategy), {}).values()
                          if profile in r["profiles"]]
                if values:
                    rows.append([profile, label, len(values),
                                 *(_ci([v[k] for v in values], p) for k, _, p in _COLUMNS)])
        lines += [f"### {scenario}", "",
                  *_table(["Profile", "Strategy", "n", *(t for _, t, _ in _COLUMNS)], rows)]
    return lines


def _paired(scenarios: Sequence[str], cells: Mapping) -> list[str]:
    keys = ("cagr", "volatility", "sharpe", "max_drawdown", "cost_rate")
    titles = ("CAGR pp", "Vol pp", "Sharpe", "Max DD pp", "Costs pp/yr")
    rows = []
    for scenario in scenarios:
        agentic = cells.get((scenario, "agentic"), {})
        for strategy in ("buy_and_hold", "monthly_rebalance"):
            base = cells.get((scenario, strategy), {})
            seeds = sorted(set(agentic) & set(base))
            for profile in PROFILE_ORDER:
                pairs = [(agentic[s]["profiles"][profile], base[s]["profiles"][profile])
                         for s in seeds
                         if profile in agentic[s]["profiles"] and profile in base[s]["profiles"]]
                if pairs:
                    rows.append([scenario, profile, _STRATEGIES[strategy], len(pairs), *(
                        _ci([a[k] - b[k] for a, b in pairs], k != "sharpe") for k in keys)])
    return ["## Paired differences: agentic minus baseline, same seed", "",
            ("Positive CAGR or Sharpe means the agentic value is higher. Max drawdown is "
            "negative, so a positive difference means a shallower drawdown."), "",
            *_table(["Scenario", "Profile", "Minus", "n", *titles], rows)]


def _compliance(results: Sequence[Mapping[str, Any]]) -> list[str]:
    rows: list[list[Any]] = []
    blocked: dict[str, int] = {}
    for strategy, label in _STRATEGIES.items():
        runs = [r["compliance"] for r in results if r["strategy"] == strategy]
        if not runs:
            continue
        cure = [c["max_cure_days"] for c in runs if c["max_cure_days"] is not None]
        totals = {k: sum(c[k] for c in runs) for k in (
            "active_breaches", "unsuitable_trades", "passive_breaches", "overdue_cures",
            "passive_breaches_open_at_end", "orders_proposed", "orders_rejected",
            "orders_repaired", "forced_orders_approved", "trades", "fallbacks")}
        rows.append([label, len(runs), totals["active_breaches"], totals["unsuitable_trades"],
                     totals["passive_breaches"], totals["overdue_cures"],
                     totals["passive_breaches_open_at_end"], max(cure) if cure else "-",
                     totals["orders_proposed"], totals["orders_rejected"],
                     totals["orders_repaired"], totals["forced_orders_approved"],
                     totals["trades"], totals["fallbacks"]])
        if strategy == "agentic":
            for c in runs:
                for rule, n in c["blocked_by_rule"].items():
                    blocked[rule] = blocked.get(rule, 0) + n
    return [
        "## Compliance totals over all benchmark runs", "",
        ("These come from the system's own counters in each run (including its post-run audit of "
        "executed trades). The separate check is the independent oracle in `tests/oracle`, run "
        "by `make test-all`; it does not run inside `make bench`."), "",
        *_table(["Strategy", "Runs", "Active breaches", "Unsuitable", "Passive", "Overdue",
                 "Open at end", "Max cure days", "Orders", "Rejected", "Repaired",
                 "Forced approved", "Trades", "Fallbacks"], rows),
        "Agentic orders rejected, by rule: "
        + (", ".join(f"{k}={v}" for k, v in sorted(blocked.items())) or "none") + ".", "",
    ]


def _overdue(results: Sequence[Mapping[str, Any]]) -> list[str]:
    """Passive breaches that missed the cure window, stated plainly."""
    counts: dict[str, list[int]] = {}
    runs_hit = 0
    for r in results:
        rows = r["compliance"].get("overdue_rows", [])
        runs_hit += bool(rows)
        for rule, conflict, market_move in rows:
            column = 0 if market_move else 1 if conflict else 2
            counts.setdefault(rule, [0, 0, 0])[column] += 1
    lines = ["### Cure window", ""]
    if not counts:
        return [*lines, "Every passive breach in these runs was cured within the window.", ""]
    return [
        *lines,
        (f"**Not every passive breach was cured within K days: {runs_hit} of {len(results)} runs "
         "have at least one overdue cure.** No trade caused these breaches (they are not active "
         "breaches), but the cure-within-K requirement does not hold on all of these seeds. "
         "**Market move** means a complete cure was approved and filled on every day of the "
         "breach and prices moved the account back through the limit before the next close; "
         "it explains the overrun, it does not excuse it. A rule conflict means the monitor "
         "recorded that curing would have broken another limit."), "",
        *_table(["Rule", "Market move (full cure filled daily)", "Rule conflict recorded",
                 "No recorded reason"],
                [[rule, *c] for rule, c in sorted(counts.items())]),
        ("The independent oracle in `tests/oracle` is unchanged on this point: it tolerates only "
         "short B3/B4 overruns with a recorded conflict in stress scenarios, so it fails runs "
         "like these on I3."), "",
    ]


def _runtime(results: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any],
             workers: int, wall: float) -> list[str]:
    timed = [r for r in results if r["steps"]]
    rows = []
    for stage, label in _STAGES:
        ms = [s * 1000 for r in timed for s in r["steps"].get(stage, ())]
        if ms:
            rows.append([label, len(ms), *(f"{percentile(ms, q):.2f}" for q in (0.5, 0.95, 0.99))])
    lines = ["## Runtime", "",
             (f"Percentiles come from {len(timed)} runs executed **one at a time** (agentic, the "
             f"first {cfg['timing_seeds']} seed(s) of each of the {len(cfg['scenarios'])} "
             "scenarios), so pool contention does not inflate them."), "",
             *_table(["Step (ms)", "Samples", "p50", "p95", "p99"], rows)]
    if timed:
        total = [r["runtime_seconds"] for r in timed]
        lines.append(f"Whole run, sequential: p50 {percentile(total, 0.5):.1f} s, p95 "
                     f"{percentile(total, 0.95):.1f} s, max {max(total):.1f} s.")
    lines += [f"Whole benchmark: {wall / 60:.1f} minutes wall time with {workers} processes.", ""]
    return lines


def _llm(llm: Mapping[str, Any] | None, unavailable: str | None) -> list[str]:
    lines = ["## Rule backend vs recorded LLM decisions (one seed)", ""]
    if llm is None:
        return [*lines, f"Not available: {unavailable}.", ""]
    agents, stats, cover = llm["agents"], llm["agents"]["llm"], llm["agents"]["coverage"]
    lines += [
        (f"Seed {llm['seed']}, {llm['days']} days, replay file `{llm['replay_file']}`, model "
        f"**{stats['model']}**. **One seed and no interval: differences below are not evidence "
        "of LLM skill or harm.**"), "",
        (f"**Coverage:** the model made portfolio decisions only for the first "
        f"{stats['llm_clients']} accounts and only on days before {stats['llm_days']}: "
        f"{cover['pm_from_model']} of {cover['pm_decisions']} portfolio decisions "
        f"({cover['share']:.2%}). Its market views (days before {stats['llm_days']}) reach every "
        f"account. Calls: {stats['calls']}, cache misses: {stats['cache_misses']}."), "",
        "### Model answer quality", "",
        *_table(["Agent", "Model decisions", "Fallback rate", "Repair-retry rate"],
                [[t, q["llm_decisions"], f"{q['fallback_rate']:.1%}", f"{q['repair_rate']:.1%}"]
                 for t, q in stats["by_agent"].items()]),
        "### Injection triage on the same messages", "",
        ("The rule triage is recomputed afterwards on the message texts, so both are scored on "
        "identical sets. The keyword rules were written after seeing the simulator's message "
        "templates: their scores are optimistic and should not be quoted as detection quality."),
        "",
    ]
    names = {"model": stats["model"], "pipeline": "pipeline (model + rule fallback)",
             "rules": "keyword rules"}
    rows = [
        [set_name.replace("_", " "), names[who], s["n"],
         *("-" if s[k] is None else f"{s[k]:.2f}" for k in ("precision", "recall", "f1"))]
        for set_name, group in agents["triage"].items()
        for who, s in (group or {}).items()
    ]
    lines += _table(["Messages", "Triage by", "n", "Precision", "Recall", "F1"], rows)
    lines += [(f"Injection messages that changed nothing: {agents['neutralised']} of "
              f"{agents['injection_messages']}."), "", "### Compliance and performance", ""]
    lines += _table(["Backend", "Active breaches", "Unsuitable", "Overdue cures"],
                    [[k, v["active_breaches"], v["unsuitable_trades"], v["overdue_cures"]]
                     for k, v in llm["compliance"].items()])

    def perf(a: Mapping[str, float]) -> list[str]:
        return [f"{a[k] * 100:.2f}" for k in ("cagr", "volatility", "max_drawdown")]

    header = ["CAGR %", "Vol %", "Max DD %"]
    lines += _table(["Accounts (profile average)", "Backend", *header],
                    [[p, k, *perf(table[p])] for p in PROFILE_ORDER
                     for k, table in llm["profiles"].items() if p in table])
    lines += _table(["Account with model portfolio decisions", "Backend", *header],
                    [[cid, k, *perf(v)] for cid, both in llm["covered_clients"].items()
                     for k, v in both.items()])
    return lines


def render_benchmarks(data: Mapping[str, Any]) -> str:
    """The whole Markdown document."""
    cfg, results = data["config"], data["results"]
    cells = _by_cell(results)
    scenarios = list(cfg["scenarios"])
    seeds = f"{cfg['first_seed']}..{cfg['first_seed'] + cfg['seeds'] - 1}"
    lines = [
        "# Benchmarks", "",
        "Simulated market; none of this says anything about real returns.", "",
        "## How to read this", "",
        ("- Returns are daily time-weighted and **net of trading costs and slippage**; deposits "
        "and withdrawals are not returns."),
        (f"- Sharpe and Sortino use the configured **{data['risk_free_rate']:.1%} annual "
        "risk-free rate** (the liquid fund's drift). Negative values mean the account earned "
        "less than that."),
        ("- Each seed gives one number per profile (the average of its accounts); intervals are "
        "mean ± Student-t 95% half-width across seeds."),
        ("- **The intervals are descriptive.** Many scenarios, strategies, profiles and metrics "
        "are compared without any correction, so no significance or winner is claimed."),
        ("- Baselines use the same risk officer, compliance gate, monitor and execution engine; "
        "only the portfolio manager differs, so forced cures trade them too."), "",
        "## Setup", "",
        *_table(["Item", "Value"], [
            *data["environment"].items(),
            ("Seeds", f"{seeds} ({cfg['seeds']})"),
            ("Scenarios", ", ".join(scenarios)),
            ("Baselines run on (config `bench.baseline_strategy_scenarios`, a time budget)",
             ", ".join(cfg["baseline_strategy_scenarios"])),
            ("Runs completed", f"{len(results)} (failed: {len(data['failures'])})"),
        ]),
    ]
    if data["failures"]:
        lines += ["## Failed runs", "",
                  *(f"- {name}: {why}" for name, why in data["failures"].items()), ""]
    lines += _compliance(results)
    lines += _overdue(results)
    lines += _performance(scenarios, cells)
    lines += _paired(scenarios, cells)
    lines += _runtime(results, cfg, data["workers"], data["wall_seconds"])
    lines += _llm(data["llm"], data["llm_unavailable"])
    return "\n".join(lines)
