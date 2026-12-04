"""Record / replay: offline determinism, crash-safe resume, cache misses, stable keys."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from portfolio_sim.agents.schemas import MarketView
from portfolio_sim.backends import DecisionLog, DecisionOutcome
from portfolio_sim.backends.llm import ReplayBackend
from portfolio_sim.backends.llm_prompts import cache_key
from portfolio_sim.backends.replay import (
    RecordingAborted,
    RecordingTransport,
    ReplayFile,
    ReplayTransport,
)
from tests.unit.agent_factories import make_runner
from tests.unit.llm_factories import MockEndpoint, make_backend, sensible
from tests.unit.test_llm_backend import GOOD_VIEW, analyst_request

META = {"llm_model": "mock", "llm_clients": 1, "llm_days": 10, "llm_max_calls": 100}


def recorder(endpoint: MockEndpoint, path: Path):
    return make_backend(RecordingTransport(endpoint.transport(), path, META), cadence=1)


def replayer(path: Path):
    return make_backend(ReplayTransport(ReplayFile.load(path)), cadence=1, kind=ReplayBackend)


def requests(n: int):
    return [analyst_request(day=d, ret=0.01 * (d + 1)) for d in range(n)]


def view_by_day(task: str, payload: dict, messages: list) -> object:
    return {**GOOD_VIEW, "confidence": round(payload["day"] / 10, 2)}


def test_replay_gives_identical_answers_without_the_endpoint(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    endpoint = MockEndpoint(view_by_day)
    live = recorder(endpoint, path)
    recorded = [live.decide(r) for r in requests(3)]
    for _ in range(2):
        again = replayer(path)
        assert [again.decide(r) for r in requests(3)] == recorded
        assert [vars(c) for c in again.calls] == [vars(c) for c in live.calls]
    assert len(endpoint.requests) == 3
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows[0] == {"type": "meta", **META}
    assert {r["type"] for r in rows[1:]} == {"call"}
    assert all(r["messages"] and r["response"] and r["task"] == "market_analyst"
               for r in rows[1:])


def test_crashed_recording_resumes_and_only_calls_what_is_missing(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    seen: list[int] = []

    def dies_after_three(task: str, payload: dict, messages: list) -> object:
        if len(seen) == 3:
            return httpx.ConnectError("ollama died")
        seen.append(payload["day"])
        return view_by_day(task, payload, messages)

    backend = recorder(MockEndpoint(dies_after_three), path)
    with pytest.raises(RecordingAborted):
        for r in requests(5):
            backend.decide(r)
    assert len(ReplayFile.load(path).calls) == 3  # saved at once; the failure is not written
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"type":"call","key":"half-writ')  # the machine died mid-write

    healthy = MockEndpoint(view_by_day)
    resumed = recorder(healthy, path)
    answers = [resumed.decide(r) for r in requests(5)]
    assert [json.loads(b["messages"][1]["content"])["day"] for b in healthy.requests] == [3, 4]
    assert len(ReplayFile.load(path).calls) == 5
    assert [replayer(path).decide(r) for r in requests(5)] == answers


def test_the_recording_abort_is_not_swallowed_by_the_runner(tmp_path: Path) -> None:
    backend = recorder(MockEndpoint(lambda *_: httpx.Response(404, text="no model")),
                       tmp_path / "r.jsonl")
    with pytest.raises(RecordingAborted, match="404"):
        make_runner(backend).run(analyst_request(), MarketView)


def test_cache_miss_falls_back_to_rules_and_is_logged(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    path.write_text("", encoding="utf-8")
    backend = replayer(path)
    log = DecisionLog()
    view = make_runner(backend, log=log).run(analyst_request(), MarketView)
    assert view.regime == "calm"
    assert [(c.attempt, c.status) for c in backend.calls] == [(1, "cache_miss")]
    assert log.records[-1].outcome is DecisionOutcome.FALLBACK
    assert "cache_miss" in log.records[-1].detail


def test_repaired_answers_and_timeouts_replay_the_same_way(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    outputs = ["junk", GOOD_VIEW, httpx.ReadTimeout("slow"), GOOD_VIEW]
    live = recorder(MockEndpoint(lambda *_: outputs.pop(0)), path)
    first = [live.decide(r) for r in requests(2)]
    again = replayer(path)
    assert [again.decide(r) for r in requests(2)] == first
    assert [c.status for c in again.calls] == ["invalid_json", "ok", "timeout", "ok"]
    # Resuming keeps a timeout whose retry succeeded, so nothing is called again.
    idle = MockEndpoint(sensible)
    resumed = recorder(idle, path)
    assert [resumed.decide(r) for r in requests(2)] == first and idle.requests == []


def test_unrecovered_timeouts_are_retried_on_resume(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    backend = recorder(MockEndpoint(lambda *_: httpx.ReadTimeout("slow")), path)
    log = DecisionLog()
    make_runner(backend, log=log).run(analyst_request(), MarketView)
    assert log.records[-1].outcome is DecisionOutcome.FALLBACK
    healthy = MockEndpoint(lambda *_: GOOD_VIEW)
    assert recorder(healthy, path).decide(analyst_request()).regime == "volatile"
    assert len(healthy.requests) == 1


def test_key_ignores_last_bit_float_noise() -> None:
    assert cache_key(analyst_request(vol=0.1), "m") == cache_key(
        analyst_request(vol=0.1 * (1 + 1e-12)), "m")
    assert cache_key(analyst_request(vol=0.1), "m") != cache_key(analyst_request(vol=0.101), "m")


def test_key_is_the_same_in_every_process() -> None:
    """Sets inside a request iterate in hash order, which differs between processes."""
    code = (
        "from portfolio_sim.agents.schemas import ClientFacts, ClientRelationsRequest\n"
        "from portfolio_sim.backends.llm_prompts import cache_key\n"
        "f = ClientFacts(client_id='C1', risk_profile='moderate', max_risk_score=3,\n"
        "    excluded_sectors={'TOBACCO','ENERGY','AUTO','FMCG','METALS','FINANCIALS'})\n"
        "print(cache_key(ClientRelationsRequest(day=1, client=f, events=()), 'm'))\n"
    )
    keys = {
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                       env={**os.environ, "PYTHONHASHSEED": str(seed)}).stdout
        for seed in range(4)
    }
    assert len(keys) == 1
