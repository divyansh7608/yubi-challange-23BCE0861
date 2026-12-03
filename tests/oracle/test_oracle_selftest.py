"""The artifact oracle is itself tested: a clean run passes, and each targeted tampering of a copy
of its artifacts is flagged under the right invariant (otherwise a green invariant suite would
prove nothing)."""

from __future__ import annotations

import csv
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from portfolio_sim.orchestrator import RunResult, run_simulation
from portfolio_sim.sim.settings import RunSettings
from tests.invariants.runs import UNIVERSE, small_config
from tests.oracle.run_oracle import (
    INVARIANTS,
    CureTolerance,
    OracleReport,
    check_run,
    load_run,
)

Rows = list[dict[str, Any]]


@pytest.fixture(scope="module")
def clean(tmp_path_factory: pytest.TempPathFactory) -> RunResult:
    d = tmp_path_factory.mktemp("selftest")
    return run_simulation(RunSettings(seed=11, days=60, config=small_config(d, 5, 40.0),
                                      universe=UNIVERSE, out=d / "out"))


def _read_csv(p: Path) -> tuple[list[str], list[dict[str, str]]]:
    with p.open(encoding="utf-8", newline="") as fh:
        r = csv.DictReader(fh)
        return list(r.fieldnames or []), list(r)


def _write_csv(p: Path, header: list[str], rows: list[dict[str, str]]) -> None:
    with p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _read_jsonl(p: Path) -> Rows:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x]


def _write_jsonl(p: Path, rows: Rows) -> None:
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _tampered(clean: RunResult, tmp_path: Path, edit: Callable[[Path], None]) -> OracleReport:
    d = tmp_path / "run"
    shutil.copytree(clean.run_dir, d)
    edit(d)
    return check_run(load_run(d), CureTolerance.load())


def test_clean_run_passes(clean: RunResult) -> None:
    report = check_run(load_run(clean.run_dir), CureTolerance.load())
    assert all(report.problems[i] == [] for i in INVARIANTS), report.problems
    assert report.stats["trades"] > 0 and report.stats["passive_breaches"] > 0


# --- tamperings --------------------------------------------------------------------------------


def _first_buy_trade(rows: list[dict[str, str]], not_aggressive: set[str]) -> dict[str, str]:
    return next(t for t in rows if t["side"] == "buy" and t["client_id"] in not_aggressive)


def _cautious_clients(d: Path) -> set[str]:
    return {r["client_id"] for r in _read_jsonl(d / "client_history.jsonl")
            if r["client"]["max_risk_score"] < 5}


def _swap_buy_to_unsuitable(d: Path) -> None:
    """Rewrite one executed buy (approval + trade) as a buy of CLOUDNINE_EQ (risk 5)."""
    header, trades = _read_csv(d / "trades.csv")
    t = _first_buy_trade(trades, _cautious_clients(d))
    t["instrument_id"] = "CLOUDNINE_EQ"
    _write_csv(d / "trades.csv", header, trades)
    decisions = _read_jsonl(d / "gate_decisions.jsonl")
    for dec in decisions:
        for a in dec["approved"]:
            if a["approval_id"] == t["approval_id"]:
                a["order"]["instrument_id"] = "CLOUDNINE_EQ"
    _write_jsonl(d / "gate_decisions.jsonl", decisions)


def _overdraw(d: Path) -> None:
    header, rows = _read_csv(d / "ledger.csv")
    last = rows[-1]
    rows.append({**last, "seq": str(int(last["seq"]) + 1), "type": "withdrawal",
                 "cash_delta": "-999999999999.00", "instrument_id": "", "quantity_delta": "",
                 "reference": "tamper"})
    _write_csv(d / "ledger.csv", header, rows)


def _cost_one_paisa(d: Path) -> None:
    header, rows = _read_csv(d / "ledger.csv")
    e = next(r for r in rows if r["type"] == "cost")
    from decimal import Decimal
    e["cash_delta"] = str(Decimal(e["cash_delta"]) - Decimal("0.01"))
    _write_csv(d / "ledger.csv", header, rows)


def _duplicate_trade(d: Path) -> None:
    header, rows = _read_csv(d / "trades.csv")
    rows.append({**rows[0], "trade_id": rows[0]["trade_id"] + "-DUP"})
    _write_csv(d / "trades.csv", header, rows)


def _late_fill(d: Path) -> None:
    header, rows = _read_csv(d / "trades.csv")
    rows[0]["fill_day"] = str(int(rows[0]["fill_day"]) + 1)
    _write_csv(d / "trades.csv", header, rows)


def _loosen_ips(d: Path) -> None:
    rows = _read_jsonl(d / "client_history.jsonl")
    base = next(r for r in rows if r["client"]["max_risk_score"] < 5)
    rows.append({**base, "day": 10, "client": {**base["client"], "max_risk_score": 5}})
    rows.sort(key=lambda r: (r["client_id"], r["day"]))
    _write_jsonl(d / "client_history.jsonl", rows)


def _drop_passive_record(d: Path) -> None:
    rows = _read_jsonl(d / "passive_breaches.jsonl")
    _write_jsonl(d / "passive_breaches.jsonl", rows[1:])


def _stretch_cure(d: Path) -> None:
    rows = _read_jsonl(d / "passive_breaches.jsonl")
    r = next(x for x in rows if x["rule_id"] in ("H1", "H2", "H5", "B1", "B2", "B3")
             and x["cured_day"] is not None)
    r["cured_day"] = r["opened_day"] + 8
    r["cure_days"] = 8
    _write_jsonl(d / "passive_breaches.jsonl", rows)


def _approve_unsuitable_in_gate_log(d: Path) -> None:
    """An approved batch (gate log only) buying an instrument above the client's ceiling."""
    cautious = _cautious_clients(d)
    decisions = _read_jsonl(d / "gate_decisions.jsonl")
    dec = next(x for x in decisions if x["approved"] and x["client_id"] in cautious
               and x["day"] > 0)
    order = {**dec["approved"][0]["order"], "instrument_id": "GENOMIX_EQ", "side": "buy",
             "quantity": 1, "order_id": "TAMPER-1"}
    dec["approved"].append({"approval_id": "APR-TAMPER", "approved_day": dec["day"],
                            "order": order})
    _write_jsonl(d / "gate_decisions.jsonl", decisions)


@pytest.mark.parametrize(("edit", "inv"), [
    (_swap_buy_to_unsuitable, "I2"),
    (_overdraw, "I4"),
    (_cost_one_paisa, "I5"),
    (_duplicate_trade, "I6"),
    (_late_fill, "I7"),
    (_loosen_ips, "I10"),
    (_drop_passive_record, "I3"),
    (_stretch_cure, "I3"),
    (_approve_unsuitable_in_gate_log, "I1"),
], ids=["unsuitable-buy", "overdraw", "cost-1-paisa", "dup-trade", "late-fill", "loosen-ips",
        "hide-breach", "stretch-cure", "approve-unsuitable"])
def test_tampering_is_flagged(clean: RunResult, tmp_path: Path, edit: Callable[[Path], None],
                              inv: str) -> None:
    report = _tampered(clean, tmp_path, edit)
    assert report.problems[inv], f"{inv} not flagged; problems: " + str(
        {k: v[:2] for k, v in report.problems.items() if v})


def test_tolerance_can_never_cover_hard_or_concentration_rules(tmp_path: Path) -> None:
    for rules in (["H1"], ["B3", "H5"], ["B1"]):
        p = tmp_path / "inv.yaml"
        p.write_text(f"band_cure_tolerance: {{rules: {rules}, max_extra_days: 9, "
                     "requires_conflict_evidence: true, stress_scenarios_only: true, "
                     "reason: x}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="only"):
            CureTolerance.load(p)


def test_shipped_tolerance_is_band_only_and_small() -> None:
    t = CureTolerance.load()
    assert t.rules <= {"B3", "B4"} and t.requires_conflict_evidence and t.stress_scenarios_only
    assert 0 <= t.max_extra_days <= 5 and t.reason
