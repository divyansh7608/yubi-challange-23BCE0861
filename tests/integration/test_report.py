"""report.html, its comparison runs and a tiny benchmark, end to end on a small world.

Comparisons and benchmarks use real worker processes (spawn, as on Windows).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from portfolio_sim import cli
from portfolio_sim.reporting.loader import RunData
from portfolio_sim.reporting.report import build_report
from portfolio_sim.sim import compare

ROOT = Path(__file__).resolve().parents[2]
UNIVERSE = ROOT / "config" / "universe.yaml"
DAYS = 40


def write_config(folder: Path, **reporting: Any) -> Path:
    data = yaml.safe_load((ROOT / "config" / "simulation.yaml").read_text(encoding="utf-8"))
    data["clients"]["count"] = 6
    data["clients"]["events"]["message"].update(rate=40.0, injection_share=0.5)
    shock = folder / "early_crash.yaml"
    shock.write_text("name: early_crash\nevents:\n  - {type: equity_crash, day: 20, "
                     "magnitude: -0.2, duration_days: 3}\n", encoding="utf-8")
    data["reporting"].update(run_budget_seconds=900, **reporting)
    data["bench"].update(
        seeds=2, timing_seeds=1, scenarios={"baseline": None, "early_crash": shock.as_posix()},
        baseline_strategy_scenarios=["baseline"])
    path = folder / "simulation.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(list(argv), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def args(config: Path, out: Path, *extra: str) -> list[str]:
    return ["run", "--config", str(config), "--universe", str(UNIVERSE), "--out", str(out),
            "--days", str(DAYS), "--seed", "11", *extra]


def main_run_digest(out: Path) -> dict[str, str]:
    """Hashes of the main run's artifacts and summary.json (minus wall-clock runtime)."""
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    run_dir = Path(summary.pop("run_dir"))
    summary.pop("runtime_seconds")
    digest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in run_dir.iterdir()}
    digest["summary.json"] = json.dumps(summary, sort_keys=True)
    return digest


@pytest.fixture(scope="module")
def config(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_config(tmp_path_factory.mktemp("cfg"))


@pytest.fixture(scope="module")
def reported(config: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("out")
    code, text, err = run_cli(*args(config, out))
    assert code == 0 and err == "" and "report.html" in text
    return out


def manifest_of(out: Path) -> dict[str, Any]:
    return json.loads((out / "compare" / "manifest.json").read_text(encoding="utf-8"))


def test_report_has_every_section_and_is_self_contained(reported: Path) -> None:
    html = (reported / "report.html").read_text(encoding="utf-8")
    for text in ("Active breaches", "Performance by profile against baselines", "Buy-and-hold",
                 "Monthly rebalance", "Allocation against IPS bands", "Scenario comparison",
                 "early_crash", "Injection triage"):
        assert text in html, text
    assert "Comparison unavailable" not in html
    images = re.findall(r'src="data:image/png;base64,([^"]+)"', html)
    assert len(images) == 6
    assert all(base64.b64decode(i).startswith(b"\x89PNG") for i in images)
    assert not re.search(r'(src|href)="(https?:)?//', html)


def test_baselines_use_the_same_engine_and_never_breach(reported: Path) -> None:
    runs = manifest_of(reported)["runs"]
    assert set(runs) == {"buy_and_hold", "monthly_rebalance", "scenario_early_crash"}
    for name, run_dir in runs.items():
        run = RunData(Path(run_dir))
        assert run.summary["active_breaches"] == 0 and run.summary["unsuitable_trades"] == 0, name
        assert run.summary["trades"] > 0
    assert RunData(Path(runs["buy_and_hold"])).settings["strategy"] == "buy_and_hold"


def test_report_does_not_change_the_main_run(config: Path, reported: Path,
                                             tmp_path: Path) -> None:
    code, _, _ = run_cli(*args(config, tmp_path, "--no-report"))
    assert code == 0 and not (tmp_path / "report.html").exists()
    assert not (tmp_path / "compare").exists()
    assert main_run_digest(tmp_path) == main_run_digest(reported)
    before = main_run_digest(reported)
    code, text, _ = run_cli("report", "--out", str(reported))
    assert code == 0 and "report.html" in text
    assert main_run_digest(reported) == before


def test_comparison_failure_never_breaks_the_run(
    config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(*_: Any, **__: Any) -> Any:
        raise OSError("cannot start processes")

    monkeypatch.setattr(compare, "run_with_deadline", explode)
    code, _, err = run_cli(*args(config, tmp_path))
    assert code == 0 and err == ""
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "Comparison unavailable" in html and "cannot start processes" in html


def test_exhausted_time_budget_is_reported(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["reporting"]["run_budget_seconds"] = 0
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    code, _, _ = run_cli(*args(config, tmp_path / "out"))
    assert code == 0
    html = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert "Comparison unavailable" in html and "time budget" in html


def test_a_broken_comparison_run_is_listed(reported: Path, tmp_path: Path) -> None:
    summary = json.loads((reported / "summary.json").read_text(encoding="utf-8"))
    manifest = {"runs": {"buy_and_hold": str(tmp_path / "gone")}, "failures": {}}
    path = build_report(Path(summary["run_dir"]), tmp_path / "r.html", manifest=manifest)
    assert "buy_and_hold: FileNotFoundError" in path.read_text(encoding="utf-8")


def test_report_error_is_a_warning(config: Path, tmp_path: Path,
                                   monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(*_: Any, **__: Any) -> Any:
        raise RuntimeError("no fonts")

    monkeypatch.setattr(cli, "write_run_report", explode)
    code, _, err = run_cli(*args(config, tmp_path))
    assert code == 0 and "warning: report not written" in err and "no fonts" in err


def test_report_command_without_a_run_is_an_input_error(tmp_path: Path) -> None:
    code, _, err = run_cli("report", "--out", str(tmp_path))
    assert code == cli.EXIT_INPUT_ERROR and "summary.json" in err


def test_tiny_benchmark(config: Path, tmp_path: Path) -> None:
    code, text, _ = run_cli(
        "bench", "--config", str(config), "--universe", str(UNIVERSE), "--out", str(tmp_path),
        "--days", str(DAYS), "--workers", "2", "--replay", str(tmp_path / "none.jsonl"))
    assert code == 0, text
    md = (tmp_path / "benchmarks.md").read_text(encoding="utf-8")
    # 2 seeds x (agentic on 2 scenarios + 2 baselines on 1)
    assert "Runs completed | 8 (failed: 0)" in md
    for expected in ("±", "CPU", "Python", "Config SHA-256", "6.5% annual risk-free",
                     "net of trading costs", "no significance or winner", "tests/oracle",
                     "baseline_strategy_scenarios", "one at a time", "p99", "early_crash",
                     "Paired differences", "no replay file"):
        assert expected in md, expected
    assert not (tmp_path / "runs").exists()  # benchmark runs are temporary


def test_template_ships_with_the_package() -> None:
    from portfolio_sim.reporting import report

    assert (report.TEMPLATE_DIR / "report.html.j2").is_file()
