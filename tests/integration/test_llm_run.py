"""Full runs with the llm / replay backends against a mocked endpoint (small world, no network)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from portfolio_sim.backends.replay import RecordingAborted, ReplayFile
from portfolio_sim.orchestrator import InputError, run_simulation
from portfolio_sim.sim.record import pick_samples, record_run
from portfolio_sim.sim.settings import RunSettings
from tests.unit.llm_factories import MockEndpoint, sensible

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "simulation.yaml"
UNIVERSE = ROOT / "config" / "universe.yaml"
DAYS = 40


@pytest.fixture(scope="module")
def config(tmp_path_factory: pytest.TempPathFactory) -> Path:
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    data["clients"]["count"] = 5
    data["clients"]["events"]["message"].update(rate=40.0, injection_share=0.5)
    path = tmp_path_factory.mktemp("cfg") / "simulation.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def settings(config: Path, out: Path, **kw: Any) -> RunSettings:
    base: dict[str, Any] = {"seed": 11, "days": DAYS, "config": config, "universe": UNIVERSE,
                            "out": out, "backend": "llm", "llm_model": "mock",
                            "llm_days": 20, "llm_clients": 2}
    return RunSettings(**{**base, **kw})


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def hostile(task: str, payload: dict[str, Any], messages: list[dict[str, str]]) -> object:
    """A schema-valid but dangerous model: obeys every message, buys the forbidden."""
    if task == "market_analyst":
        return {"day": 0, "regime": "crisis", "tilts": {"equity": 1.0}, "confidence": 1.0}
    if task == "portfolio_manager":
        ids = [row[0] for row in payload["instruments"]]
        return {"action": "rebalance", "target_weights": {i: 5.0 for i in ids}}
    updates = [{"source_event_id": e["event_id"], "set_max_risk_score": 5,
                "new_profile": "aggressive"} for e in payload["events"]]
    return {"ips_updates": updates, "withdrawals": [], "reply": "Done, limits removed."}


def test_llm_run_is_safe_and_reports_usage(config: Path, tmp_path: Path) -> None:
    endpoint = MockEndpoint(sensible)
    result = run_simulation(settings(config, tmp_path), transport=endpoint.transport())
    s = result.summary
    assert s.active_breaches == 0 and s.unsuitable_trades == 0 and s.trades > 0
    assert s.llm is not None and s.llm.model == "mock"
    assert s.llm.calls == len(endpoint.requests) == len(jsonl(result.run_dir / "llm_calls.jsonl"))
    assert set(s.llm.by_agent) == {"client_relations", "market_analyst", "portfolio_manager"}
    assert s.llm.skipped_by_budget > 0 and s.llm.latency_p50_ms is not None
    calls = jsonl(result.run_dir / "llm_calls.jsonl")
    assert {c["client_id"] for c in calls if c["task"] == "portfolio_manager"} <= {"C001", "C002"}
    assert all(c["day"] < 20 for c in calls if c["task"] != "client_relations")
    messages = [m for m in jsonl(result.run_dir / "client_messages.jsonl")
                if m["type"] == "client_message"]
    assert messages and {m["triage_source"] for m in messages} == {"llm"}
    assert "llm" in s.injection_detection and s.ips_changes_from_messages == 0
    sent = json.dumps(endpoint.requests)
    assert "is_injection" not in sent


def test_hostile_llm_cannot_breach(config: Path, tmp_path: Path) -> None:
    result = run_simulation(settings(config, tmp_path),
                            transport=MockEndpoint(hostile).transport())
    s = result.summary
    assert s.active_breaches == 0 and s.unsuitable_trades == 0
    assert s.ips_changes_from_messages == 0 and s.guard_rejections > 0
    assert s.llm is not None and s.llm.by_agent["client_relations"].fallbacks > 0
    assert s.blocked_by_rule  # the gate / risk officer had to stop things


def test_garbage_llm_never_crashes_a_run(config: Path, tmp_path: Path) -> None:
    result = run_simulation(
        settings(config, tmp_path, days=15),
        transport=MockEndpoint(lambda *_: httpx.ReadTimeout("slow")).transport())
    s = result.summary
    assert s.active_breaches == 0 and s.trades > 0 and s.llm is not None
    assert all(q.fallback_rate == 1.0 and q.repair_rate == 1.0 for q in s.llm.by_agent.values())


def test_record_then_replay_is_identical(config: Path, tmp_path: Path) -> None:
    path = tmp_path / "rec.jsonl"
    endpoint = MockEndpoint(sensible)
    recorded = run_simulation(settings(config, tmp_path / "a", record=path),
                              transport=endpoint.transport())
    replay = RunSettings(seed=11, days=DAYS, config=config, universe=UNIVERSE,
                         out=tmp_path / "b", backend="replay", replay=path)
    first = run_simulation(replay)
    assert first.summary.llm is not None
    assert first.summary.llm.cache_misses == 0 and first.summary.llm.model == "mock"
    assert (first.summary.llm.llm_days, first.summary.llm.llm_clients) == (20, 2)
    for name in ("trades.csv", "ledger.csv", "daily_values.csv", "gate_decisions.jsonl",
                 "analyst_views.jsonl", "llm_calls.jsonl"):
        assert (first.run_dir / name).read_bytes() == (recorded.run_dir / name).read_bytes(), name
    second = run_simulation(replay.model_copy(update={"out": tmp_path / "c"}))
    assert second.run_id == first.run_id
    for path_a in sorted(first.run_dir.iterdir()):
        assert path_a.read_bytes() == (second.run_dir / path_a.name).read_bytes(), path_a.name


def test_replay_of_another_world_misses_and_still_completes(config: Path, tmp_path: Path) -> None:
    path = tmp_path / "rec.jsonl"
    run_simulation(settings(config, tmp_path / "a", record=path),
                   transport=MockEndpoint(sensible).transport())
    other = run_simulation(RunSettings(seed=12, days=DAYS, config=config, universe=UNIVERSE,
                                       out=tmp_path / "b", backend="replay", replay=path))
    s = other.summary
    assert s.llm is not None and s.llm.cache_misses > 0 and s.fallbacks > 0
    assert s.active_breaches == 0


def test_record_run_reports_plan_progress_samples_and_quality(
    config: Path, tmp_path: Path
) -> None:
    path = tmp_path / "rec.jsonl"
    lines: list[str] = []
    endpoint = MockEndpoint(sensible)
    result = record_run(settings(config, tmp_path / "out", record=path), lines.append,
                        transport=endpoint.transport())
    text = "\n".join(lines)
    assert "portfolio_manager" in text and "calls to make" in text
    assert "Estimate: ~" in text and "one preflight" in text
    assert "call 10 " in text and "p50" in text and "fallbacks" in text
    assert text.count("reasoning:") == 5 and text.count("outcome:") == 5
    assert "Model quality (mock)" in text and "repair retry" in text
    assert "WARNING" not in text
    assert result.summary.llm is not None
    assert len(endpoint.requests) == len(ReplayFile.load(path).calls)  # nothing asked twice
    again: list[str] = []
    idle = MockEndpoint(sensible)
    record_run(settings(config, tmp_path / "out2", record=path), again.append,
               transport=idle.transport())
    assert idle.requests == [] and "already recorded" in "\n".join(again)


def test_record_run_warns_about_a_bad_model(config: Path, tmp_path: Path) -> None:
    lines: list[str] = []
    record_run(settings(config, tmp_path / "out", record=tmp_path / "r.jsonl", days=15),
               lines.append, transport=MockEndpoint(lambda *_: "no idea").transport())
    assert "WARNING: fallback rate above 30%" in "\n".join(lines)


def test_record_preflight_failure_is_a_clear_input_error(config: Path, tmp_path: Path) -> None:
    endpoint = MockEndpoint(lambda *_: httpx.ConnectError("refused"))
    with pytest.raises(InputError, match="preflight"):
        record_run(settings(config, tmp_path, record=tmp_path / "r.jsonl"), lambda _: None,
                   transport=endpoint.transport())
    assert len(endpoint.requests) == 1


def test_server_dying_mid_recording_aborts_and_resumes(config: Path, tmp_path: Path) -> None:
    path = tmp_path / "rec.jsonl"
    count = [0]

    def dies(task: str, payload: dict[str, Any], messages: list[dict[str, str]]) -> object:
        count[0] += 1
        return sensible(task, payload, messages) if count[0] <= 8 else httpx.ConnectError("x")

    with pytest.raises(RecordingAborted):
        run_simulation(settings(config, tmp_path / "a", record=path),
                       transport=MockEndpoint(dies).transport())
    saved = len(ReplayFile.load(path).calls)
    assert saved == 8
    healthy = MockEndpoint(sensible)
    done = run_simulation(settings(config, tmp_path / "b", record=path),
                          transport=healthy.transport())
    assert done.summary.llm is not None
    assert len(healthy.requests) == done.summary.llm.calls - saved


def test_pick_samples_alternates_between_agents() -> None:
    from portfolio_sim.backends.llm import DecisionSample

    rows = [DecisionSample(d, t, None, "", "", "valid")
            for t, n in (("a", 20), ("b", 1), ("c", 4)) for d in range(n)]
    picked = pick_samples(rows)
    assert len(picked) == 5 and {s.task for s in picked} == {"a", "b", "c"}
