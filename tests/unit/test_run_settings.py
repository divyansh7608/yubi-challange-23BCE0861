"""RunSettings: config defaults, backend availability and the deterministic run id."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from portfolio_sim.config_io import load_yaml
from portfolio_sim.sim.settings import RunSettings, file_digest
from tests.unit.market_factories import CONFIG_DIR

SIM = CONFIG_DIR / "simulation.yaml"
UNI = CONFIG_DIR / "universe.yaml"


def resolved(**kw: object) -> RunSettings:
    s = RunSettings(config=SIM, universe=UNI, **kw)  # type: ignore[arg-type]
    return s.resolve(load_yaml(SIM))


def test_resolve_fills_defaults_from_config() -> None:
    s = resolved()
    data = load_yaml(SIM)
    assert (s.seed, s.days, s.cadence) == (
        data["seed"], data["trading_days"], data["orchestrator"]["review_every_days"])


def test_explicit_values_win_over_config() -> None:
    s = resolved(seed=7, days=60, cadence=3)
    assert (s.seed, s.days, s.cadence) == (7, 60, 3)


def test_run_id_requires_resolved_settings() -> None:
    with pytest.raises(ValueError, match="resolve"):
        RunSettings(config=SIM, universe=UNI).run_id()


def test_run_id_stable_and_ignores_output_dir() -> None:
    a = resolved(seed=1, days=60)
    b = resolved(seed=1, days=60, out=Path("elsewhere"))
    assert a.run_id() == b.run_id()
    assert len(a.run_id()) == 12


def test_run_id_changes_with_seed_days_backend_cadence_scenario() -> None:
    base = resolved(seed=1, days=60).run_id()
    assert resolved(seed=2, days=60).run_id() != base
    assert resolved(seed=1, days=61).run_id() != base
    assert resolved(seed=1, days=60, cadence=2).run_id() != base
    crash = CONFIG_DIR / "scenarios" / "crash.yaml"
    assert resolved(seed=1, days=60, scenario=crash).run_id() != base


def test_run_id_depends_on_file_content_not_path(tmp_path: Path) -> None:
    copy = tmp_path / "sim.yaml"
    shutil.copy(SIM, copy)
    a = resolved(seed=1, days=60)
    b = RunSettings(config=copy, universe=UNI, seed=1, days=60).resolve(load_yaml(copy))
    assert a.run_id() == b.run_id()
    copy.write_text(copy.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    assert b.run_id() != a.run_id()


def test_file_digest_ignores_line_endings(tmp_path: Path) -> None:
    (tmp_path / "a").write_bytes(b"x: 1\ny: 2\n")
    (tmp_path / "b").write_bytes(b"x: 1\r\ny: 2\r\n")
    assert file_digest(tmp_path / "a") == file_digest(tmp_path / "b")


def test_llm_defaults_come_from_config_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "some-model")
    s = resolved(backend="llm", llm_days=7)
    cfg = load_yaml(SIM)["llm"]
    assert (s.llm_clients, s.llm_days, s.llm_max_calls, s.llm_model) == (
        cfg["llm_clients"], 7, cfg["max_calls"], "some-model")
    monkeypatch.delenv("LLM_MODEL")
    assert resolved(backend="llm").llm_model == "qwen2.5:7b"
    rule = resolved()
    assert (rule.llm_clients, rule.llm_model) == (None, None)


def test_replay_takes_model_and_budget_from_the_file_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_MODEL", "ignored-for-replay")
    path = tmp_path / "r.jsonl"
    meta = {"type": "meta", "llm_model": "m1", "llm_clients": 2, "llm_days": 9,
            "llm_max_calls": 50}
    path.write_text(json.dumps(meta), encoding="utf-8")
    s = resolved(backend="replay", replay=path)
    assert (s.llm_model, s.llm_clients, s.llm_days, s.llm_max_calls) == ("m1", 2, 9, 50)
    assert resolved(backend="replay", replay=path, llm_days=3).llm_days == 3
    with pytest.raises(ValueError, match="not found"):
        resolved(backend="replay", replay=tmp_path / "none.jsonl")


def test_record_and_replay_files_need_their_backend() -> None:
    with pytest.raises(ValidationError):
        RunSettings(record=Path("x.jsonl"))
    with pytest.raises(ValidationError):
        RunSettings(backend="llm", replay=Path("x.jsonl"))


def test_run_id_ignores_record_path_but_not_budget() -> None:
    a = resolved(backend="llm", record=Path("a.jsonl"))
    assert a.run_id() == resolved(backend="llm").run_id()
    assert resolved(backend="llm", llm_days=1).run_id() != a.run_id()
    assert "record" not in a.public_dict()


def test_invalid_settings_rejected() -> None:
    with pytest.raises(ValidationError):
        RunSettings(backend="gpt")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RunSettings(days=1)
    with pytest.raises(ValidationError):
        RunSettings(seed=-1)
    with pytest.raises(ValidationError):
        RunSettings(unknown=1)  # type: ignore[call-arg]


def test_public_dict_has_no_output_dir() -> None:
    assert "out" not in resolved().public_dict()


@settings(max_examples=50, deadline=None)
@given(seed=st.integers(0, 2**31), days=st.integers(2, 2000), cadence=st.integers(1, 30))
def test_run_id_is_a_function_of_the_settings(seed: int, days: int, cadence: int) -> None:
    a = RunSettings(config=SIM, universe=UNI, seed=seed, days=days, cadence=cadence)
    b = RunSettings(config=SIM, universe=UNI, seed=seed, days=days, cadence=cadence,
                    out=Path("x"))
    assert a.run_id() == b.run_id()
    assert a.run_id() != a.model_copy(update={"seed": seed + 1}).run_id()
