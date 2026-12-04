"""Page 1 - Run Setup: inputs, validation, Run button with progress."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from portfolio_sim.backends.llm_config import LLMEndpoint, llm_config_from_mapping
from portfolio_sim.backends.replay import DEFAULT_REPLAY_PATH
from portfolio_sim.config_io import load_yaml
from portfolio_sim.dashboard import runner
from portfolio_sim.sim.compare import run_comparisons
from portfolio_sim.sim.settings import RunSettings

from .common import Context

CONFIG = Path("config/simulation.yaml")
UNIVERSE = Path("config/universe.yaml")
SCENARIO_DIR = Path("config/scenarios")
BACKEND_LABELS = {
    "rule": "Rule-based (default, offline)",
    "replay": "LLM replay (recorded answers, offline)",
    "llm": "Live LLM (Ollama / OpenAI-compatible)",
    "adversarial": "Adversarial (attacks the gate)",
}


def _show_problem(problem: runner.FormProblem) -> None:
    st.error(f"**{problem.title}**\n\n" + "\n".join(f"- {p}" for p in problem.problems))


def _file_input(ctx: Context, label: str, types: list[str], key: str) -> Path | None:
    upload = st.file_uploader(f"Upload {label}", type=types, key=f"{key}_upload")
    typed = st.text_input(f"... or path to a {label} on this machine", key=f"{key}_path",
                          placeholder="leave empty for the default")
    if upload is not None:
        return runner.save_upload(ctx.out, upload.name, upload.getvalue())
    if typed.strip():
        return Path(typed.strip())
    return None


def _limits_form(config: Path) -> dict[str, Any]:
    current = runner.editable_limits(config)
    edited: dict[str, Any] = {"compliance": {}, "profiles": {}}
    with st.expander("Compliance limits (edit to run with a modified copy of the config)"):
        cols = st.columns(len(runner.COMPLIANCE_LIMITS))
        for col, (key, help_text) in zip(cols, runner.COMPLIANCE_LIMITS, strict=True):
            value = current["compliance"][key]
            if isinstance(value, int):
                edited["compliance"][key] = col.number_input(
                    key, min_value=1, value=value, step=1, help=help_text, key=f"lim_{key}")
            else:
                edited["compliance"][key] = col.number_input(
                    key, min_value=0.0, max_value=1.0, value=float(value), step=0.01,
                    format="%.3f", help=help_text, key=f"lim_{key}")
        for profile, values in current["profiles"].items():
            st.markdown(f"**{profile}** IPS limits")
            cols = st.columns(len(runner.PROFILE_LIMITS))
            edited["profiles"][profile] = {
                key: col.number_input(f"{key} ({profile})", min_value=0.0, max_value=1.0,
                                      value=float(values[key]), step=0.01, format="%.3f",
                                      help=help_text, key=f"lim_{profile}_{key}")
                for col, (key, help_text) in zip(cols, runner.PROFILE_LIMITS, strict=True)
            }
    return edited


def _form(ctx: Context) -> tuple[RunSettings, runner.LLMChoice | None, bool] | None:
    defaults = load_yaml(CONFIG)
    c1, c2, c3 = st.columns(3)
    seed = c1.number_input("Seed", min_value=0, value=int(defaults["seed"]), step=1)
    days = c2.number_input("Trading days", min_value=2, value=int(defaults["trading_days"]),
                           step=1)
    scenarios = {"baseline (no injected events)": None}
    scenarios.update({p.stem: p for p in sorted(SCENARIO_DIR.glob("*.yaml"))})
    scenario = scenarios[c3.selectbox("Scenario", list(scenarios))]
    backend = st.radio("Decision backend", list(BACKEND_LABELS), horizontal=True,
                       format_func=BACKEND_LABELS.__getitem__, key="backend")
    llm: runner.LLMChoice | None = None
    extra: dict[str, Any] = {}
    if backend == "llm":
        cfg = llm_config_from_mapping(defaults)
        b1, b2 = st.columns(2)
        extra["llm_clients"] = b1.number_input("LLM for the first N clients' PM reviews",
                                               min_value=0, value=cfg.llm_clients)
        extra["llm_days"] = b2.number_input("LLM on days < N (PM and analyst)", min_value=0,
                                            value=cfg.llm_days)
    if backend == "llm":
        env = LLMEndpoint.from_env()
        m1, m2 = st.columns(2)
        model = m1.text_input("Model", value=env.model)
        base_url = m2.text_input("Base URL", value=env.base_url,
                                 help="Docker: http://host.docker.internal:11434/v1")
        if model.strip() and base_url.strip():
            llm = runner.LLMChoice(model=model.strip(), base_url=base_url.strip())
        st.caption("Each model call can take tens of seconds on a CPU; keep N small.")
    if backend == "replay":
        extra["replay"] = Path(st.text_input("Replay file", value=DEFAULT_REPLAY_PATH.as_posix()))
        st.caption("Replay uses the LLM budget recorded in the file's header.")
    st.subheader("Inputs")
    f1, f2 = st.columns(2)
    with f1:
        clients = _file_input(ctx, "clients file (YAML or CSV)", ["yaml", "yml", "csv"],
                              "clients")
    with f2:
        universe = _file_input(ctx, "universe file (YAML)", ["yaml", "yml"], "universe")
    config = runner.config_with_limits(CONFIG, _limits_form(CONFIG), ctx.out)
    baselines = st.checkbox("Also run the baselines (buy-and-hold, monthly rebalance) for the "
                            "Overview comparison", value=True)
    try:
        settings = RunSettings(seed=int(seed), days=int(days), scenario=scenario,
                               backend=backend, config=config, universe=universe or UNIVERSE,
                               clients=clients, out=ctx.out, **extra)
    except ValueError as exc:
        _show_problem(runner.FormProblem("Invalid settings", [str(exc)]))
        return None
    return settings, llm, baselines


def render(ctx: Context) -> None:
    """Draw the page."""
    st.title("Run Setup")
    st.write("Choose the inputs and run the simulation. Every input is validated by the same "
             "code as the command line; nothing here changes how the system decides.")
    form = _form(ctx)
    if form is None:
        return
    settings, llm, baselines = form
    v, r = st.columns(2)
    if v.button("Validate inputs", key="validate"):
        try:
            resolved = runner.validate(settings, llm)
        except runner.FormProblem as problem:
            _show_problem(problem)
        else:
            st.success(f"Inputs are valid (run id {resolved.run_id()}).")
    if r.button("Run simulation", type="primary", key="run"):
        bar = st.progress(0.0, text="starting...")

        def progress(day: int, n_days: int) -> None:
            bar.progress((day + 1) / n_days, text=f"day {day + 1} / {n_days}")

        try:
            with st.spinner("Simulating..."):
                result = runner.run(settings, progress, llm)
        except runner.FormProblem as problem:
            _show_problem(problem)
            return
        s = result.summary
        st.success(f"Run {result.run_id} finished in {result.runtime_seconds:.1f} s: "
                   f"{s.active_breaches} active breaches, {s.passive_breaches} passive breaches, "
                   f"{s.trades} trades.")
        if baselines and settings.strategy == "agentic":
            with st.spinner("Running the baselines through the same gate and engine..."):
                _, unavailable = run_comparisons(settings, result.run_id, result.runtime_seconds)
            if unavailable:
                st.warning(f"Comparisons unavailable: {unavailable}")
        st.session_state["next_run_dir"] = result.run_dir.as_posix()
        st.info("Open **Overview** to see the results of this run.")
