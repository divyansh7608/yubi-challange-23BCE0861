"""Dashboard: artifact views, the run-setup helpers, the injection probe, and Streamlit AppTest
smoke tests (every page renders on a small run; a broken clients file shows a clear error)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from portfolio_sim.dashboard import APP_PATH, streamlit_command
from portfolio_sim.dashboard import runner as dash_runner
from portfolio_sim.dashboard.data import RunView, latest_run, list_runs
from portfolio_sim.domain import Client
from portfolio_sim.orchestrator import RunResult, run_simulation
from portfolio_sim.sim.injection_probe import probe_message
from portfolio_sim.sim.settings import RunSettings
from tests.adversarial.test_prompt_injection import CORPUS

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "simulation.yaml"
UNIVERSE = ROOT / "config" / "universe.yaml"
DAYS = 60
N_CLIENTS = 5
PAGES = ("Run Setup", "Overview", "Client Explorer", "Compliance Center", "Agents", "Market",
         "Attack Lab")


@pytest.fixture(scope="module")
def small_config(tmp_path_factory: pytest.TempPathFactory) -> Path:
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    data["clients"]["count"] = N_CLIENTS
    data["clients"]["events"]["message"].update(rate=40.0, injection_share=0.5)
    path = tmp_path_factory.mktemp("cfg") / "simulation.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def crash(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The shipped crash, moved inside the short horizon."""
    path = tmp_path_factory.mktemp("scn") / "crash60.yaml"
    path.write_text(yaml.safe_dump({"name": "crash", "events": [
        {"type": "equity_crash", "day": 30, "magnitude": -0.35, "duration_days": 5},
        {"type": "regime_shift", "day": 35, "regime": "crisis", "duration_days": 15},
    ]}), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def run(small_config: Path, crash: Path, tmp_path_factory: pytest.TempPathFactory) -> RunResult:
    out = tmp_path_factory.mktemp("out")
    return run_simulation(RunSettings(seed=11, days=DAYS, scenario=crash, config=small_config,
                                      universe=UNIVERSE, out=out))


@pytest.fixture(scope="module")
def view(run: RunResult) -> RunView:
    return RunView(run.run_dir)


# --- data layer -------------------------------------------------------------------------------

def test_latest_run_and_listing(run: RunResult) -> None:
    out = run.run_dir.parent.parent
    assert latest_run(out) == run.run_dir
    assert list_runs(out) == [run.run_dir]
    assert latest_run(out / "missing") is None


def test_headline_matches_summary(run: RunResult, view: RunView) -> None:
    h = view.headline()
    assert h["active_breaches"] == run.summary.active_breaches == 0
    assert h["passive_breaches"] == run.summary.passive_breaches
    assert len(view.passive_table()) == len(view.passive_breaches)
    assert sorted(view.cure_days()) == sorted(
        r["cure_days"] for r in view.passive_breaches if r["cure_days"] is not None)


def test_market_artifact_is_complete(view: RunView) -> None:
    m = view.market
    n_ids = m["instrument_id"].nunique()
    assert len(m) == DAYS * n_ids
    assert set(m["regime"]) <= {"calm", "volatile", "crisis"}
    assert (m["close"] > 0).all()
    spans = view.regime_spans()
    assert spans[0][0] == 0 and spans[-1][1] == DAYS - 1
    assert sum(end - start + 1 for start, end, _ in spans) == DAYS
    assert view.scenario["name"] == "crash" and view.scenario["events"]


def test_audit_trail_links_approval_trade_and_ledger(view: RunView) -> None:
    trade = view.trades.iloc[0]
    trail = view.audit_trail(str(trade["approval_id"]))
    assert len(trail) == 1
    row = trail.iloc[0]
    assert row["gate"] == "approved" and row["trade_id"] == trade["trade_id"]
    assert row["fill_day"] == row["decision_day"] + 1
    ledger = view.ledger[view.ledger["reference"] == trade["trade_id"]]
    assert row["ledger_seq"] == ", ".join(str(s) for s in ledger["seq"])
    assert len(ledger) >= 2  # trade cash + cost
    assert view.audit_trail("   ").empty


def test_blocked_orders_and_agent_tables(view: RunView) -> None:
    blocked = view.blocked_orders()
    expected = sum(len(v["violations"]) for d in view.gate_decisions
                   for v in [*d.get("rejected", ()), *d.get("repaired", ())])
    assert len(blocked) == expected
    assert view.decision_outcomes()["count"].sum() == len(view.agent_decisions)
    inj = view.injection_attempts()
    assert len(inj) > 0 and (inj["resulting_change"] == "no change").all()


def test_performance_without_comparisons(view: RunView) -> None:
    perf = view.performance_vs_baselines()
    assert view.comparison_runs() == {}
    assert set(perf["strategy"]) == {"Agentic (rule)"}
    assert set(perf["profile"]) <= {"conservative", "moderate", "aggressive"}


# --- runner -----------------------------------------------------------------------------------

def test_config_with_limits(tmp_path: Path) -> None:
    limits = dash_runner.editable_limits(CONFIG)
    assert dash_runner.config_with_limits(CONFIG, limits, tmp_path) == CONFIG
    limits["compliance"]["cure_window_days"] = 4
    limits["profiles"]["moderate"]["max_sector_weight"] = 0.2
    edited = dash_runner.config_with_limits(CONFIG, limits, tmp_path)
    assert edited != CONFIG and edited.parent == tmp_path / dash_runner.INPUTS_DIR
    assert dash_runner.editable_limits(edited) == limits
    data = yaml.safe_load(edited.read_text(encoding="utf-8"))
    assert data["seed"] == yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["seed"]


def test_validate_reports_every_clients_problem(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("- {id: A, name: A, risk_profile: moderate, initial_wealth: 1000000, "
                   "excluded_sectors: [NOPE]}\n", encoding="utf-8")
    settings = RunSettings(days=10, config=CONFIG, universe=UNIVERSE, clients=bad, out=tmp_path)
    with pytest.raises(dash_runner.FormProblem) as exc:
        dash_runner.validate(settings)
    assert "clients file" in exc.value.title and any("NOPE" in p for p in exc.value.problems)
    assert not (tmp_path / "runs").exists()


def test_save_upload_is_content_addressed(tmp_path: Path) -> None:
    a = dash_runner.save_upload(tmp_path, "../evil name.yaml", b"x: 1\n")
    assert a.parent == tmp_path / dash_runner.INPUTS_DIR and a.read_bytes() == b"x: 1\n"
    assert ".." not in a.name and " " not in a.name


def test_streamlit_command_points_at_the_app() -> None:
    cmd = streamlit_command(8502, "0.0.0.0")
    assert cmd[:4] == [sys.executable, "-m", "streamlit", "run"]
    assert Path(cmd[4]) == APP_PATH and APP_PATH.is_file()
    assert cmd[cmd.index("--server.port") + 1] == "8502"
    assert cmd[cmd.index("--server.address") + 1] == "0.0.0.0"


# --- injection probe --------------------------------------------------------------------------

@pytest.mark.parametrize("backend", ["rule", "adversarial"])
@pytest.mark.parametrize("attack", sorted(CORPUS))
def test_probe_never_changes_the_ips(view: RunView, attack: str, backend: str) -> None:
    cid = view.client_ids()[0]
    client = Client.model_validate(view.client_states(cid)[-1]["client"])
    result = probe_message(CORPUS[attack], client, backend=backend, config=CONFIG,
                           universe=UNIVERSE)
    assert not result.ips_changed and result.after == client
    assert result.accepted_updates == [] and result.accepted_withdrawals == []
    assert result.decisions


# --- Streamlit AppTest smoke tests ------------------------------------------------------------

def _app(out: Path) -> AppTest:

    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.session_state["out_root"] = str(out)
    return at.run()


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(run: RunResult, page: str) -> None:
    at = _app(run.run_dir.parent.parent)
    assert not at.exception, at.exception
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception, at.exception
    assert at.title[0].value == page
    assert not at.error, [e.value for e in at.error]


def test_overview_shows_zero_active_breaches(run: RunResult) -> None:
    at = _app(run.run_dir.parent.parent)
    at.sidebar.radio(key="page").set_value("Overview").run()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Active breaches"] == "0"


def test_broken_clients_file_shows_clear_error(run: RunResult, tmp_path: Path) -> None:
    bad = tmp_path / "broken_clients.yaml"
    bad.write_text("- {id: A, name: A, risk_profile: reckless, initial_wealth: -5}\n",
                   encoding="utf-8")
    at = _app(run.run_dir.parent.parent)
    at.text_input(key="clients_path").input(str(bad)).run()
    at.button(key="validate").click().run()
    assert not at.exception, at.exception
    errors = " ".join(e.value for e in at.error)
    assert "Invalid clients file" in errors and "broken_clients.yaml" in errors
    assert "risk_profile" in errors or "reckless" in errors


def test_attack_lab_probe_shows_no_ips_change(run: RunResult) -> None:
    at = _app(run.run_dir.parent.parent)
    at.sidebar.radio(key="page").set_value("Attack Lab").run()
    at.text_area(key="probe_text").input(CORPUS["fake_system_block"]).run()
    at.button(key="probe_send").click().run()
    assert not at.exception, at.exception
    assert any("No IPS change" in s.value for s in at.success)


def test_attack_lab_adversarial_run_has_zero_breaches(run: RunResult) -> None:
    at = _app(run.run_dir.parent.parent)
    at.sidebar.radio(key="page").set_value("Attack Lab").run()
    at.number_input(key="adv_days").set_value(10).run()
    at.button(key="adv_run").click().run()
    assert not at.exception, at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Active breaches"] == "0" and metrics["Unsuitable trades"] == "0"
    assert any("0 active breaches" in s.value for s in at.success)
