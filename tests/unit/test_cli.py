"""CLI parsing and input-error handling (no full simulation here; see tests/integration)."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from portfolio_sim.cli import EXIT_INPUT_ERROR, main, parse_args, settings_from_args


def run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(list(argv), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_run_is_the_default_subcommand() -> None:
    assert parse_args([]).command == "run"
    assert parse_args(["--seed", "7"]).seed == 7
    assert parse_args(["run", "--seed", "7"]).seed == 7


def test_arguments_map_to_settings() -> None:
    ns = parse_args(["run", "--seed", "3", "--days", "40", "--scenario", "s.yaml", "--backend",
                     "rule", "--clients", "c.csv", "--cadence", "2", "--out", "o"])
    s = settings_from_args(ns)
    assert (s.seed, s.days, s.cadence, s.backend) == (3, 40, 2, "rule")
    assert (s.scenario, s.clients, s.out) == (Path("s.yaml"), Path("c.csv"), Path("o"))
    defaults = settings_from_args(parse_args([]))
    assert (defaults.seed, defaults.days, defaults.scenario, defaults.clients) == (
        None, None, None, None)


def test_unknown_backend_is_an_argparse_error() -> None:
    with pytest.raises(SystemExit) as exc:
        parse_args(["--backend", "gpt"])
    assert exc.value.code == 2


def test_missing_replay_file_exits_2(tmp_path: Path) -> None:
    code, out, err = run_cli("--backend", "replay", "--replay", str(tmp_path / "none.jsonl"),
                             "--days", "5", "--out", str(tmp_path))
    assert code == EXIT_INPUT_ERROR and out == ""
    assert "none.jsonl" in err and "not found" in err


def test_llm_arguments_map_to_settings() -> None:
    s = settings_from_args(parse_args(["--backend", "llm", "--record", "r.jsonl",
                                       "--llm-clients", "2", "--llm-days", "30",
                                       "--llm-max-calls", "99"]))
    assert (s.record, s.llm_clients, s.llm_days, s.llm_max_calls) == (
        Path("r.jsonl"), 2, 30, 99)
    code, _, err = run_cli("--record", "r.jsonl")
    assert code == EXIT_INPUT_ERROR and "record needs" in err


def test_invalid_clients_file_lists_every_problem_and_exits_2(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "- {id: A, name: A, risk_profile: reckless, initial_wealth: 1000000}\n"
        "- {id: B, name: B, risk_profile: moderate, initial_wealth: 0}\n",
        encoding="utf-8",
    )
    code, out, err = run_cli("--clients", str(bad), "--days", "5", "--out", str(tmp_path))
    assert code == EXIT_INPUT_ERROR and out == ""
    assert "invalid clients file" in err
    assert "client #1 (A): risk_profile" in err and "client #2 (B): initial_wealth" in err
    assert not (tmp_path / "runs").exists()


def test_bad_config_and_scenario_exit_2(tmp_path: Path) -> None:
    code, _, err = run_cli("--config", str(tmp_path / "nope.yaml"), "--out", str(tmp_path))
    assert code == EXIT_INPUT_ERROR and "nope.yaml" in err
    sc = tmp_path / "sc.yaml"
    sc.write_text("name: bad\nevents: [{type: suspension, day: 3, instrument_id: NOPE}]\n",
                  encoding="utf-8")
    code, _, err = run_cli("--scenario", str(sc), "--days", "10", "--out", str(tmp_path))
    assert code == EXIT_INPUT_ERROR and "NOPE" in err
    code, _, err = run_cli("--days", "1", "--out", str(tmp_path))
    assert code == EXIT_INPUT_ERROR and "days" in err


def test_dashboard_subcommand_parses() -> None:
    ns = parse_args(["dashboard", "--port", "8600", "--address", "0.0.0.0"])
    assert (ns.command, ns.port, ns.address) == ("dashboard", 8600, "0.0.0.0")
    assert parse_args(["dashboard"]).port == 8501