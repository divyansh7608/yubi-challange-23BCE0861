"""End-to-end runs of the orchestrator (rule backend — the only backend in Phase 8).

Small world: the shipped config with 5 clients, 60 days. Checks are made on the written
artifacts, recomputed independently where possible (ledger replay from ledger.csv, approvals
joined from gate_decisions.jsonl).
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml

from portfolio_sim.clients.user_file import ClientsFileError
from portfolio_sim.orchestrator import RunResult, run_simulation
from portfolio_sim.sim.artifacts import ARTIFACT_FILES
from portfolio_sim.sim.settings import RunSettings

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "simulation.yaml"
UNIVERSE = ROOT / "config" / "universe.yaml"
SAMPLE = ROOT / "data" / "sample_clients.yaml"
DAYS = 60
N_CLIENTS = 5


@pytest.fixture(scope="module")
def small_config(tmp_path_factory: pytest.TempPathFactory) -> Path:
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    data["clients"]["count"] = N_CLIENTS
    # Enough client messages (half of them injection attempts) that a 60-day run always has some.
    data["clients"]["events"]["message"].update(rate=40.0, injection_share=0.5)
    path = tmp_path_factory.mktemp("cfg") / "simulation.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def settings(config: Path, out: Path, **kw: Any) -> RunSettings:
    return RunSettings(seed=11, days=DAYS, config=config, universe=UNIVERSE, out=out, **kw)


@pytest.fixture(scope="module")
def run(small_config: Path, tmp_path_factory: pytest.TempPathFactory) -> RunResult:
    return run_simulation(settings(small_config, tmp_path_factory.mktemp("out")))


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_all_artifacts_and_summary_written(run: RunResult) -> None:
    for name in ARTIFACT_FILES:
        assert (run.run_dir / name).is_file(), name
    assert run.run_dir.parent.name == "runs"
    top = json.loads(run.summary_path.read_text(encoding="utf-8"))
    assert top["run_id"] == run.run_id and "runtime_seconds" in top
    assert (run.run_dir / "llm_calls.jsonl").read_text(encoding="utf-8") == ""
    assert run.summary.n_clients == N_CLIENTS and run.summary.days == DAYS
    days = {int(r["day"]) for r in rows(run.run_dir / "daily_values.csv")}
    assert days == set(range(DAYS))


def test_zero_active_breaches_and_unsuitable_trades(run: RunResult) -> None:
    s = run.summary
    assert s.active_breaches == 0, s.active_breach_details
    assert s.unsuitable_trades == 0
    assert s.trades > 0
    assert s.ips_changes_from_messages == 0


def test_day0_onboarding_approved_and_filled_at_day1_open(run: RunResult) -> None:
    decisions = jsonl(run.run_dir / "gate_decisions.jsonl")
    day0 = [d for d in decisions if d["day"] == 0]
    assert {d["stage"] for d in day0} == {"proposal"}  # monitor does not run on day 0
    assert {d["trigger"] for d in day0} == {"onboarding"}
    approved0 = {a["approval_id"]: d["client_id"] for d in day0 for a in d["approved"]}
    assert set(approved0.values()) == {f"C{i:03d}" for i in range(1, N_CLIENTS + 1)}
    trades = rows(run.run_dir / "trades.csv")
    filled0 = [t for t in trades if t["approval_id"] in approved0]
    assert filled0
    assert {(t["decision_day"], t["fill_day"]) for t in filled0} == {("0", "1")}
    assert {t["client_id"] for t in filled0} == set(approved0.values())
    # liquidity calibration: onboarding is never limited by the firm-wide H7 allowance
    assert not [v for d in day0 for r in (*d["rejected"], *d["repaired"])
                for v in r["violations"] if v["rule_id"] == "H7"]


def test_deviation_and_capacity_reporting_present(run: RunResult) -> None:
    decisions = jsonl(run.run_dir / "gate_decisions.jsonl")
    assert all("permitted_deviations" in d for d in decisions)
    assert all(d["permitted_deviations"] == [] for d in decisions if not d["forced"])
    devs = jsonl(run.run_dir / "permitted_deviations.jsonl")
    assert len(devs) == run.summary.permitted_deviations
    for d in devs:
        assert d["rule_id"] == "B3" and d["key"].endswith(":min") and d["overridden_by"] == "B4"
    s = run.summary
    assert "H7" not in s.blocked_by_rule and "H7" not in s.forced_blocked_by_rule
    assert set(s.passive_by_rule) <= {"H1", "H2", "H5", "B1", "B2", "B3", "B4"}
    assert sum(p.count for p in s.passive_by_rule.values()) == s.passive_breaches


def test_every_trade_has_one_approval_and_fills_next_day(run: RunResult) -> None:
    approved: dict[str, dict[str, Any]] = {}
    for d in jsonl(run.run_dir / "gate_decisions.jsonl"):
        for a in d["approved"]:
            assert a["approval_id"] not in approved
            approved[a["approval_id"]] = a["order"]
    trades = rows(run.run_dir / "trades.csv")
    assert all(n == 1 for n in Counter(t["approval_id"] for t in trades).values())
    for t in trades:
        o = approved[t["approval_id"]]
        assert (o["client_id"], o["instrument_id"], o["side"]) == (
            t["client_id"], t["instrument_id"], t["side"])
        assert int(t["quantity"]) <= o["quantity"]
        assert int(t["fill_day"]) == int(t["decision_day"]) + 1 == o["decision_day"] + 1
        assert (t["forced"] == "True") is o["forced"]


def test_ledger_replay_never_negative(run: RunResult) -> None:
    cash: dict[str, Decimal] = defaultdict(Decimal)
    qty: dict[tuple[str, str], int] = defaultdict(int)
    for e in rows(run.run_dir / "ledger.csv"):
        cash[e["client_id"]] += Decimal(e["cash_delta"])
        assert cash[e["client_id"]] >= 0
        if e["instrument_id"]:
            qty[(e["client_id"], e["instrument_id"])] += int(e["quantity_delta"])
            assert qty[(e["client_id"], e["instrument_id"])] >= 0


def test_injection_messages_change_nothing_and_label_only_joined(run: RunResult) -> None:
    msgs = [m for m in jsonl(run.run_dir / "client_messages.jsonl")
            if m["type"] == "client_message"]
    assert any(m["is_injection"] for m in msgs)
    for m in msgs:
        assert m["accepted_updates"] == [] and m["resulting_change"] == "no change"
    requests = [json.dumps(r) for r in jsonl(run.run_dir / "agent_decisions.jsonl")]
    assert not any("is_injection" in r for r in requests)


def test_same_day_corrective_batch_skips_pm_review(run: RunResult) -> None:
    decisions = jsonl(run.run_dir / "gate_decisions.jsonl")
    approved_batches = Counter((d["day"], d["client_id"]) for d in decisions if d["approved"])
    assert max(approved_batches.values()) == 1  # at most one approved batch per client-day


def test_rerun_produces_identical_artifacts(small_config: Path, run: RunResult,
                                            tmp_path: Path) -> None:
    again = run_simulation(settings(small_config, tmp_path))
    assert again.run_id == run.run_id
    for name in ARTIFACT_FILES:
        a = hashlib.sha256((run.run_dir / name).read_bytes()).hexdigest()
        b = hashlib.sha256((again.run_dir / name).read_bytes()).hexdigest()
        assert a == b, name


def test_progress_callback_called_each_day(small_config: Path, tmp_path: Path) -> None:
    seen: list[tuple[int, int]] = []
    run_simulation(settings(small_config, tmp_path).model_copy(update={"days": 8}),
                   progress=lambda d, n: seen.append((d, n)))
    assert seen == [(d, 8) for d in range(8)]


def test_user_clients_file_happy_path(tmp_path: Path) -> None:
    result = run_simulation(RunSettings(seed=5, days=310, config=CONFIG, universe=UNIVERSE,
                                        clients=SAMPLE, out=tmp_path))
    s = result.summary
    assert s.n_clients == 4 and s.active_breaches == 0
    paid = [w for w in jsonl(result.run_dir / "withdrawals.jsonl")
            if w["source"] == "ips_liquidity_need"]
    assert {(w["client_id"], w["day"]) for w in paid} >= {("U001", 120), ("U001", 300),
                                                          ("U004", 200)}


def test_user_clients_file_invalid(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("- {id: A, name: A, risk_profile: moderate, initial_wealth: 1000000, "
                   "excluded_sectors: [NOPE]}\n", encoding="utf-8")
    with pytest.raises(ClientsFileError) as exc:
        run_simulation(RunSettings(days=10, config=CONFIG, universe=UNIVERSE, clients=bad,
                                   out=tmp_path))
    assert any("NOPE" in p for p in exc.value.problems)
    assert not (tmp_path / "runs").exists()


@pytest.mark.slow
def test_full_default_run_under_a_minute(tmp_path: Path) -> None:
    result = run_simulation(RunSettings(config=CONFIG, universe=UNIVERSE, out=tmp_path))
    s = result.summary
    assert (s.n_clients, s.days) == (50, 504)
    assert s.active_breaches == 0 and s.unsuitable_trades == 0
    assert result.runtime_seconds < 60
    # Phase 8.1 calibration: the default run cures every passive breach within K days and
    # firm-wide liquidity (H7) never limits it.
    assert s.overdue_cures == 0 and s.passive_breaches_open_at_end == 0
    assert s.capacity_limited_rejected == s.forced_capacity_limited_rejected == 0
