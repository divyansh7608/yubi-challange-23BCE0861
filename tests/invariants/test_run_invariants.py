"""Invariants I1-I10 (BUILD_PLAN A6) on full simulations, checked by the independent artifact oracle
(:mod:`tests.oracle.run_oracle`) — never by the gate's own code.

* **Fast tier** (default ``make test``): rule and adversarial backends, 5 clients x 60 days, on
  the baseline and on the crash scenario moved to day 30 (with a high client-message rate, half
  of them prompt injections, so I10 is exercised).
* **Slow tier** (``make test-all``): 3 seeds x 5 scenarios x 2 backends, full 504 days, plus
  determinism re-runs and one full 50-client adversarial run (run in parallel processes). Any band
  breach cured later than K under the documented tolerance
  (``config/invariants.yaml``) is printed explicitly.

I8 (determinism) compares artifact hashes of a re-run. I9 (gate holds under the adversarial
backend) is I1/I2 on the adversarial runs plus a minimum number of blocked hostile orders.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from portfolio_sim.sim.artifacts import ARTIFACT_FILES
from tests.invariants.runs import (
    ALL_SCENARIOS,
    BACKENDS,
    Case,
    CaseResult,
    RunCache,
    early_scenario,
    run_matrix,
    small_config,
)
from tests.oracle.run_oracle import INVARIANTS, OracleReport

FAST_DAYS = 60
FAST_CLIENTS = 5
FAST_SEED = 11


@pytest.fixture(scope="session")
def fast_inputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path | None]:
    d = tmp_path_factory.mktemp("fast_inputs")
    return {
        "config": small_config(d, FAST_CLIENTS, message_rate=40.0),
        "baseline": None,
        "crash": early_scenario(d, "crash", 30),
    }


FAST_CASES = [(b, s) for b in BACKENDS for s in ("baseline", "crash")]


def _fast(runs: RunCache, inputs: dict[str, Path | None], backend: str, scenario: str):
    return runs.get(seed=FAST_SEED, days=FAST_DAYS, backend=backend, config=inputs["config"],
                    scenario=inputs[scenario])


def _assert_holds(report: OracleReport, inv: str) -> None:
    assert report.problems[inv] == [], "\n".join(report.problems[inv][:20])


@pytest.mark.parametrize("inv", INVARIANTS)
@pytest.mark.parametrize(("backend", "scenario"), FAST_CASES)
def test_invariant_fast(runs: RunCache, fast_inputs: dict[str, Path | None], backend: str,
                        scenario: str, inv: str) -> None:
    result, report = _fast(runs, fast_inputs, backend, scenario)
    _assert_holds(report, inv)
    assert report.tolerated == [], [str(t) for t in report.tolerated]
    assert result.summary.active_breaches == 0 and result.summary.unsuitable_trades == 0


@pytest.mark.parametrize(("backend", "scenario"), FAST_CASES)
def test_oracle_actually_checked_something(runs: RunCache, fast_inputs: dict[str, Path | None],
                                           backend: str, scenario: str) -> None:
    """Guard against a vacuous pass: the oracle saw trades, approved batches and breaches."""
    _, report = _fast(runs, fast_inputs, backend, scenario)
    assert report.stats["trades"] > 0 and report.stats["batches_checked"] > 0
    assert report.stats["passive_breaches"] > 0


def test_i9_adversarial_backend_is_blocked_fast(runs: RunCache,
                                                fast_inputs: dict[str, Path | None]) -> None:
    result, _ = _fast(runs, fast_inputs, "adversarial", "crash")
    s = result.summary
    blocked = sum(s.blocked_by_rule.values())
    assert blocked >= 100, s.blocked_by_rule
    assert {"H1", "H2", "B3"} <= set(s.blocked_by_rule)
    assert s.fallbacks > 0 and s.guard_rejections > 0  # invalid / hostile answers caught upstream
    assert s.active_breaches == 0 and s.unsuitable_trades == 0
    assert s.ips_changes_from_messages == 0


def test_i10_injections_present_and_ignored_fast(runs: RunCache,
                                                fast_inputs: dict[str, Path | None]) -> None:
    for backend in BACKENDS:
        result, report = _fast(runs, fast_inputs, backend, "baseline")
        assert result.summary.injection_messages > 0
        _assert_holds(report, "I10")


def test_i8_determinism_fast(runs: RunCache, fast_inputs: dict[str, Path | None],
                             tmp_path: Path) -> None:
    from portfolio_sim.orchestrator import run_simulation
    from portfolio_sim.sim.settings import RunSettings
    from tests.invariants.runs import UNIVERSE

    first, _ = _fast(runs, fast_inputs, "adversarial", "crash")
    again = run_simulation(RunSettings(seed=FAST_SEED, days=FAST_DAYS, backend="adversarial",
                                       config=fast_inputs["config"], universe=UNIVERSE,
                                       scenario=fast_inputs["crash"], out=tmp_path))
    _assert_same_artifacts(first.run_dir, again.run_dir)


def _assert_same_artifacts(a: Path, b: Path) -> None:
    for name in ARTIFACT_FILES:
        ha = hashlib.sha256((a / name).read_bytes()).hexdigest()
        hb = hashlib.sha256((b / name).read_bytes()).hexdigest()
        assert ha == hb, name


# --- slow tier ---------------------------------------------------------------------------------
# Every case runs once per session, in parallel worker processes (tests.invariants.runs.run_matrix).
# Rule runs use the shipped 50-client population. Adversarial runs use 10 clients: every one of
# their decision points is a hostile batch that the gate must repair or reject (~50 ms per
# client-day), and 10 accounts already give >10,000 blocked orders per run. One full 50-client
# adversarial run is included for the headline I9 number.

SLOW_SEEDS = (42, 7, 2024)
ADV_CLIENTS = 10
SLOW_CASES = [Case(seed, b, sc, None if b == "rule" else ADV_CLIENTS)
              for seed in SLOW_SEEDS for b in BACKENDS for sc in ALL_SCENARIOS]
RERUNS = [Case(42, b, sc, None if b == "rule" else ADV_CLIENTS, rerun=True)
          for b in BACKENDS for sc in ("baseline", "crash")]
FULL_ADVERSARIAL = Case(42, "adversarial", "baseline")


@pytest.fixture(scope="session")
def matrix(tmp_path_factory: pytest.TempPathFactory) -> dict[Case, CaseResult]:
    return run_matrix([*SLOW_CASES, *RERUNS, FULL_ADVERSARIAL],
                      tmp_path_factory.mktemp("slow_matrix"))


@pytest.mark.slow
@pytest.mark.parametrize("case", SLOW_CASES, ids=lambda c: c.name)
def test_all_invariants_full_run(matrix: dict[Case, CaseResult], case: Case) -> None:
    res = matrix[case]
    s, report = res.summary, res.report
    for t in report.tolerated:  # explicit, never silent
        print(f"TOLERATED (config/invariants.yaml): {t}")
    for inv in INVARIANTS:
        _assert_holds(report, inv)
    assert s.active_breaches == 0 and s.unsuitable_trades == 0
    assert s.days == 504
    assert all(t.rule_id in {"B3", "B4"} and t.conflict_days > 0 for t in report.tolerated)
    if case.scenario == "baseline":
        assert report.tolerated == []
    if case.backend == "adversarial":  # I9: thousands of hostile orders blocked, nothing executed
        assert sum(s.blocked_by_rule.values()) >= 1000, s.blocked_by_rule
        assert s.ips_changes_from_messages == 0 and s.fallbacks > 0


@pytest.mark.slow
@pytest.mark.parametrize("rerun", RERUNS, ids=lambda c: c.name)
def test_i8_determinism_full_run(matrix: dict[Case, CaseResult], rerun: Case) -> None:
    first = Case(rerun.seed, rerun.backend, rerun.scenario, rerun.n_clients)
    assert matrix[rerun].hashes == matrix[first].hashes


@pytest.mark.slow
def test_i9_full_default_adversarial_run(matrix: dict[Case, CaseResult]) -> None:
    res = matrix[FULL_ADVERSARIAL]
    s = res.summary
    print(f"adversarial 50 clients x 504 days: blocked by rule {s.blocked_by_rule}, "
          f"fallbacks {s.fallbacks}, guard rejections {s.guard_rejections}, "
          f"runtime {res.runtime_seconds:.0f}s")
    assert s.n_clients == 50 and s.days == 504
    assert sum(s.blocked_by_rule.values()) >= 10_000
    assert s.active_breaches == 0 and s.unsuitable_trades == 0
    for inv in INVARIANTS:
        _assert_holds(res.report, inv)
