# Autonomous Portfolio Management — multi-agent, zero-breach by construction

Yubi Challenge, Problem 5. A multi-agent system manages **50 client accounts** over a **simulated
2-year horizon** (504 trading days) and proves, with automated tests, **zero active compliance
breaches and zero unsuitable trades**.

The one idea: **agents propose, code disposes.** Agents (rule-based, a local LLM, a replay of
recorded LLM answers, or a deliberate attacker) only *propose*. A deterministic Compliance Gate
checks the projected post-trade portfolio of every batch and issues approvals; the execution
engine accepts nothing else. Safety is a property of the architecture, not of the model.

## Quick start

```bash
docker build -t yubi .
docker run --rm yubi                    # full default run: 50 clients, 504 days, rule backend
```

or, with [uv](https://docs.astral.sh/uv/) and Python 3.12:

```bash
make install    # uv sync (all versions pinned in pyproject.toml + uv.lock)
make run        # same default run; prints a summary, writes reports/report.html
```

The default run needs no API key and no network (`docker run --rm --network none yubi` works) and
finishes well under 3 minutes (measured timings: see the final verification report).

## Architecture

```mermaid
flowchart LR
    subgraph Agents["Agents (propose only)"]
        MA[Market Analyst]
        CR[Client Relations]
        PM[Portfolio Manager]
    end
    BE{{"Decision backend<br/>rule | llm | replay | adversarial"}}
    MA & CR & PM -- request --> BE
    BE -- "JSON → Pydantic<br/>(invalid → rule fallback, logged)" --> MA & CR & PM
    CR -- IPS updates / withdrawals --> G1[IPSGuard<br/>deterministic]
    G1 -- accepted changes --> CL[(Client IPS)]
    PM -- RebalanceProposal --> RO[Risk Officer<br/>deterministic scaling]
    RO -- orders --> GATE[Compliance Gate<br/>H1–H7, B1–B5, G1–G6<br/>projected post-trade portfolio]
    MON[Compliance Monitor<br/>daily passive-breach scan] -- forced corrective orders --> GATE
    GATE -- "ApprovedOrder (approval id)" --> EX[Execution engine<br/>fills at t+1 open + costs]
    GATE -- rejections + reasons --> AUD[(Audit log)]
    EX --> LED[(Append-only ledger<br/>Decimal cash)]
    LED -- portfolios --> MON
    LED -- portfolios --> PM
```

The gate, IPSGuard, Risk Officer, monitor, execution engine and ledger are plain deterministic code;
no LLM is ever called from them. The gate's `review()` (agent proposals) and `review_forced()`
(monitor cures) are separate entry points, so an agent cannot spoof a forced order.

### One trading day `t` (`src/portfolio_sim/orchestrator.py`)

1. **Fills** — every approval decided on `t-1` is filled at today's open (with cost + slippage).
2. **Client events** — deposits are booked; withdrawals requests, profile changes, exclusion
   requests and free-text messages go to the Client Relations agent; its proposals pass the IPSGuard
   (free-text messages carry no authority).
3. **Compliance Monitor** — scans every account for passive breaches (drift, downgrades) and sends
   corrective orders through `gate.review_forced()` only.
4. **Decisions** — the Market Analyst forms a view from prices up to `t`; accounts with a trigger
   (weekly schedule, regime change, credit event, client event) go Portfolio Manager → Risk Officer →
   `gate.review()`, in sorted `client_id` order.
5. **Submit** — approvals are queued for the `t+1` open.
6. **Withdrawals** due today are paid; daily values are recorded at the close.

Agents only see `history(t)` / `state_at(t)`; nothing after day `t` is reachable (no look-ahead).

### Compliance rules (policy as code, `src/portfolio_sim/compliance/rules.py`)

| Hard rules (never violated) | Band rules (a trade may never create or worsen a breach) |
|---|---|
| H1 instrument exists, not excluded | B1 single-issuer weight |
| H2 suitability: risk score ≤ client ceiling | B2 sector weight |
| H3 no short selling | B3 asset-class bands |
| H4 no leverage (cash ≥ 0 after costs) | B4 portfolio volatility ceiling |
| H5 cash reserve for withdrawals due in 10 days | B5 monthly turnover cap |
| H6 no buys in suspended/defaulted instruments | |
| H7 order ≤ 10% of average daily volume (firm-wide) | |

**Active vs passive breach.** An *active* breach is a trade that creates or worsens a violation:
it must be zero, and the gate guarantees it. A *passive* breach is caused by the market (drift, a
downgrade), not by a trade: the monitor detects it and must cure it within **K = 3 trading days**
(days on which the instrument cannot trade are not counted).

## The three LLM modes

| Mode | Command | Network |
|---|---|---|
| Rule-based (default) | `make run` / `docker run --rm yubi` | none |
| Replay of recorded LLM answers | `make replay` / `docker run --rm --network none yubi --backend replay` | none |
| Live LLM (Ollama, any OpenAI-compatible endpoint) | `ollama pull qwen2.5:3b`, then `make record` (records into `data/llm_replay/default.jsonl`) or `uv run python -m portfolio_sim run --backend llm` | local Ollama |

The endpoint is configured only by environment variables (`LLM_BASE_URL`, `LLM_API_KEY`,
`LLM_MODEL`; see `.env.example`). From Docker, reach the host's Ollama with:

```bash
docker run --rm -e LLM_BASE_URL=http://host.docker.internal:11434/v1 -e LLM_MODEL=qwen2.5:3b \
  yubi --backend llm
```

The model is asked only at decision points and within a budget (`llm:` in
`config/simulation.yaml`: Portfolio Manager for the first 3 clients on days < 60, the analyst on
days < 60, Client Relations for every message, ≤ 1000 calls); everything else is decided by the
rules. Every answer is validated against a Pydantic schema; invalid JSON or schema → one repair
retry → rule fallback, logged. Replay is keyed by a hash of (agent, prompt-template version, model,
request); a cache miss falls back to the rules and is reported.

## User inputs

```bash
uv run python -m portfolio_sim run --seed 7 --days 504 \
    --scenario config/scenarios/crash.yaml \
    --clients data/sample_clients.yaml \
    --universe config/universe.yaml --config config/simulation.yaml --out reports
```

* `--seed` — master seed for the market and the clients (same seed + backend ⇒ identical
  artifacts). `--days` — trading days.
* `--scenario` — `config/scenarios/{crash,rate_shock,credit_event,suspension}.yaml`
  (none = baseline). Scenario events must fall inside the horizon: the shipped crash (day 250, then a
  crisis regime from day 255) needs `--days` ≥ 256, and the sample clients file has a withdrawal on
  day 300.
* `--backend rule|llm|replay|adversarial`; `--strategy agentic|buy_and_hold|monthly_rebalance`.
* `--universe` — instruments (`config/universe.yaml`, 35 instruments: 20 equities, 9 corporate
  bonds, 4 government bonds, a liquid fund, a gold ETF).
* `--config` — every parameter (clients, compliance limits, K, costs, cadence, LLM budget).
* `--clients` — your own client profiles (YAML or CSV), validated with the same models and
  feasibility checks as generated clients; an invalid file exits with code 2 and lists every
  problem. YAML example (`data/sample_clients.yaml`):

```yaml
clients:
  - id: U002
    name: Vikram Mehta
    risk_profile: moderate          # conservative | moderate | aggressive
    initial_wealth: 8000000         # INR
    excluded_sectors: [TOBACCO]     # optional; also excluded_instruments
    liquidity_needs:                # optional scheduled withdrawals
      - {day: 200, amount: 100000, description: home renovation}
    ips_overrides:                  # optional; max_risk_score always comes from the profile
      max_portfolio_volatility: 0.09
```

CSV columns: `id, name, risk_profile, initial_wealth`, optional `excluded_sectors`,
`excluded_instruments` (`;`-separated), `liquidity_needs` (`day:amount;day:amount`) and flat
override columns (`max_issuer_weight, max_sector_weight, min_cash_weight, max_monthly_turnover,
max_portfolio_volatility`).

## Dashboard

```bash
make dashboard                                   # http://localhost:8501
docker run --rm -p 8501:8501 yubi dashboard      # same, from the image
```

Pages: **Run Setup** (seed, days, scenario, backend — rule / replay / live Ollama with model and
base URL — upload clients and universe files, edit key compliance limits, Run with progress),
**Overview** (active breaches, passive breaches and cure times, performance by profile vs
baselines), **Client Explorer** (IPS, value, allocation vs bands, trades, messages), **Compliance
Center** (blocked orders by rule with reasons, passive breaches with recorded reasons, searchable
audit trail decision → approval → trade → ledger), **Agents** (analyst views, LLM reasoning,
fallbacks, injections neutralised), **Market** (prices with regime shading and scenario events),
**Attack Lab** (run the adversarial backend live; type any injection message and see that the IPS
does not change). The dashboard has no business logic: it calls `run_simulation()` and reads the
run's artifacts.

## Tests and benchmarks

```bash
make test       # fast suite (unit, integration, adversarial, dashboard smoke tests)
make test-all   # + slow multi-seed invariant runs checked by an independent oracle
make lint       # ruff
make bench      # 20 seeds x 5 scenarios (+ baselines) -> reports/benchmarks.md
```

* `tests/unit` — every rule (pass and fail cases), the gate, monitor, ledger, agents, backends;
  Hypothesis property tests (any random batch → the approved subset never breaks a hard rule or
  worsens a band).
* `tests/invariants` + `tests/oracle` — full simulations over seeds × scenarios × backends checked
  by an **independent oracle** that recomputes every invariant (I1–I10) from the artifacts, not
  with the gate's code. Acceptance rules for late cures live in `config/invariants.yaml`.
* `tests/adversarial` — the adversarial backend (thousands of hostile orders → 0 breaches) and a
  prompt-injection corpus fed to the rule agent and to a mocked LLM that obeys the injection.

`make bench` reports mean ± 95% CI per profile and scenario, compliance totals, cure windows,
runtime percentiles, environment, and a rule vs LLM-replay comparison: see
`reports/benchmarks.md`.

## Artifacts

Each run writes `reports/runs/<run_id>/` (`run_id` = hash of the settings and input files, so a
rerun overwrites the same folder byte for byte) and `reports/summary.json`:

| File | Content |
|---|---|
| `settings.json`, `metrics.json` | resolved inputs; summary counters and per-client flows |
| `daily_values.csv` | value, cash and asset-class weights per client per day |
| `analyst_views.jsonl`, `proposals.jsonl`, `agent_decisions.jsonl` | every agent decision and its outcome |
| `gate_decisions.jsonl` | approvals, repairs, rejections with rule ids and reasons |
| `trades.csv`, `ledger.csv`, `execution_events.jsonl` | fills, the append-only ledger, the execution audit |
| `passive_breaches.jsonl`, `permitted_deviations.jsonl` | every passive breach with open/cure day and reason |
| `client_messages.jsonl`, `client_history.jsonl`, `withdrawals.jsonl` | client events, how each was handled, IPS over time |
| `llm_calls.jsonl` | every model call (empty for the rule backend) |
| `market.csv`, `scenario.json` | price path with the true regime, the scenario (reporting only) |

`make run` also writes `reports/report.html` (static, self-contained) with baseline and scenario
comparisons in `reports/compare/`.

## Repository layout

```
config/                 simulation.yaml, universe.yaml, invariants.yaml, scenarios/
data/                   sample_clients.yaml, llm_replay/default.jsonl (recorded LLM answers)
src/portfolio_sim/
  domain/               Pydantic models, Decimal money
  market/               universe, factor-model simulator with regimes, scenarios
  clients/              generator, events, user clients file, IPSGuard
  compliance/           rules, gate, monitor, corrective planner, optimiser, risk model
  risk/                 Risk Officer
  backends/             rule-based, LLM, replay, adversarial, baselines
  agents/               Market Analyst, Client Relations, Portfolio Manager
  execution/            engine, ledger
  sim/                  world wiring, artifacts, summary, bench, record, comparisons
  reporting/            metrics, report.html, benchmarks.md
  dashboard/            Streamlit app (views/) reading run artifacts
  orchestrator.py       the daily loop; cli.py
tests/                  unit/, integration/, invariants/, oracle/, adversarial/
scripts/plot_market.py  quick plot of simulated price paths
```

## Known limitations

* **Passive drift from fills and costs.** The gate projects a batch at the decision day's close
  (with a price buffer); fills happen at the next open and pay costs. The difference can move an
  account slightly outside a band. That is counted as a passive breach and cured by the monitor,
  never as an active one.
* **H7 depends on client order.** Firm-wide liquidity is allocated first come, first served in
  sorted `client_id` order; a later client may be clipped on a busy day (reported as
  capacity-limited, not as a rule violation).
* **Total-return prices.** Coupons and dividends are reinvested in the price (drift); there are no
  separate cash distributions.
* **Simulated market.** A seeded factor model with regime switching and injected scenarios, not
  historical data. Results show the system's behaviour, not achievable returns.
* **The small local model.** `qwen2.5:3b` (CPU) detects injections with lower recall than the
  keyword rules, and decides only a small share of all decisions because of the call budget. It
  never matters for safety: free-text messages carry no authority and the IPSGuard and the gate
  are deterministic.
* **Crash-scenario cure overruns.** In the crash scenario a further price fall can re-breach a
  limit right after a cure. In `make bench` (seeds 1001–1020) 18 of the agentic system's 45,632
  passive breaches took longer than K: all in the crash scenario, all B3 equity-minimum breaches
  opened during the 5-day crash, cured in 4–5 trading days (at most K + 2), each recorded as a
  market move. Every other scenario cured within K. The run summary's `overdue_cures` is never
  adjusted (see `reports/benchmarks.md`, "Cure window").
