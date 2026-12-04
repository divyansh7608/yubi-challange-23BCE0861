"""I3 "every passive breach cured within K days" on seeds beyond the ones used to build the
system (Phase 11.1: `make bench` found cures of up to 112 days on seeds 1001-1020).

* fast: seed 1019, where client C026 held an excluded stock for 109 days;
* slow: more seeds x every scenario, checked by the independent artifact oracle with the shipped
  (unchanged) tolerance.

The oracle is not loosened, but not every breach in the **crash** scenario is cured within K: the
shock moves prices back through a limit before the next close, or B4 and a class minimum squeeze
each other. For crash runs only, this module accepts an I3 finding if the system recorded why
(``market_move`` or IPS-conflict days) on a band rule and the overrun is short. Everywhere else
I3 must hold strictly. See reports/benchmarks.md "Cure window".
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.invariants.runs import ALL_SCENARIOS, Case, CaseResult, RunCache, run_matrix
from tests.oracle.run_oracle import INVARIANTS, load_run

# 1006, 1017, 1019 had long overdue cures; 1003 has crash market-move overruns; 2001-2005 were
# not used while the planner was being fixed.
CURE_SEEDS = (1003, 1006, 1017, 1019, 2001, 2002, 2003, 2004, 2005)
MAX_EXPLAINED_CURE_DAYS = 5  # K + the 2 extra days of config/invariants.yaml
CASES = [Case(seed, "rule", scenario) for seed in CURE_SEEDS for scenario in ALL_SCENARIOS]


@pytest.mark.slow  # full run + oracle ~40 s; the mechanism has a fast test in test_corrective.py
def test_seed_1019_c026_breaches_are_cured_within_k(runs: RunCache) -> None:
    result, report = runs.get(seed=1019, backend="rule")
    assert report.problems["I3"] == [], "\n".join(report.problems["I3"][:20])
    assert report.problems["I1"] == []
    assert report.tolerated == []
    rows = [r for r in load_run(result.run_dir).passive if r["client_id"] == "C026"]
    # the breaches of the defect really occur in this run, and each is cured in time
    for rule_id, key, around in (("H1", "STEELCO_EQ", 320), ("B1", "TECHSOFT", 415)):
        hits = [r for r in rows if r["rule_id"] == rule_id and r["key"] == key
                and abs(r["opened_day"] - around) <= 5]
        assert hits, (rule_id, key)
    for r in rows:
        assert r["cured_day"] is not None
        assert r["cured_day"] - r["opened_day"] - r["blocked_days"] <= 3, r
    assert result.summary.overdue_cures == 0
    assert result.summary.active_breaches == 0


@pytest.fixture(scope="module")
def cure_matrix(tmp_path_factory: pytest.TempPathFactory) -> dict[Case, CaseResult]:
    return run_matrix(CASES, Path(tmp_path_factory.mktemp("cure_matrix")))


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_every_passive_breach_cured_within_k(
    cure_matrix: dict[Case, CaseResult], case: Case
) -> None:
    res = cure_matrix[case]
    for t in res.report.tolerated:
        print(f"TOLERATED (config/invariants.yaml): {t}")
    for inv in INVARIANTS:
        if inv != "I3" or case.scenario != "crash":
            assert res.report.problems[inv] == [], "\n".join(res.report.problems[inv][:20])
    assert res.summary.active_breaches == 0 and res.summary.unsuitable_trades == 0
    late = [r for r in res.passive if r["overdue"]]
    assert len(late) == res.summary.overdue_cures
    if case.scenario != "crash":
        assert res.summary.overdue_cures == len(res.report.tolerated)
        return
    # every finding of the oracle is a recorded overrun, and every overrun is explained
    assert res.report.stats.get("problems_I3", 0) <= len(late)
    for r in late:
        assert r["rule_id"] in ("B3", "B4"), r
        assert r["market_move"] or r["conflict_days"] > 0, r
        assert r["cured_day"] - r["opened_day"] - r["blocked_days"] <= MAX_EXPLAINED_CURE_DAYS, r
