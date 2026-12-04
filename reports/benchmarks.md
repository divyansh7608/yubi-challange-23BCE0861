# Benchmarks

Simulated market; none of this says anything about real returns.

## How to read this

- Returns are daily time-weighted and **net of trading costs and slippage**; deposits and withdrawals are not returns.
- Sharpe and Sortino use the configured **6.5% annual risk-free rate** (the liquid fund's drift). Negative values mean the account earned less than that.
- Each seed gives one number per profile (the average of its accounts); intervals are mean ± Student-t 95% half-width across seeds.
- **The intervals are descriptive.** Many scenarios, strategies, profiles and metrics are compared without any correction, so no significance or winner is claimed.
- Baselines use the same risk officer, compliance gate, monitor and execution engine; only the portfolio manager differs, so forced cures trade them too.

## Setup

| Item | Value |
|---|---|
| CPU | Intel64 Family 6 Model 154 Stepping 3, GenuineIntel |
| Logical cores | 20 |
| OS | Windows-11-10.0.26300-SP0 |
| Python | 3.12.16 |
| Packages | numpy 2.5.5, pandas 3.1.2, pydantic 2.14.4, matplotlib 3.11.2, jinja2 3.1.6, httpx 0.28.1, pyyaml 6.0.4 |
| Config SHA-256 | e71d4f0a6219fe87 |
| Universe SHA-256 | 9c27d9dcf1e5aa3c |
| Seeds | 1001..1020 (20) |
| Scenarios | baseline, crash, rate_shock, credit_event, suspension |
| Baselines run on (config `bench.baseline_strategy_scenarios`, a time budget) | baseline |
| Runs completed | 140 (failed: 0) |

## Compliance totals over all benchmark runs

These come from the system's own counters in each run (including its post-run audit of executed trades). The separate check is the independent oracle in `tests/oracle`, run by `make test-all`; it does not run inside `make bench`.

| Strategy | Runs | Active breaches | Unsuitable | Passive | Overdue | Open at end | Max cure days | Orders | Rejected | Repaired | Forced approved | Trades | Fallbacks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Agentic | 100 | 0 | 0 | 45632 | 18 | 91 | 5 | 2055426 | 19864 | 5793 | 480643 | 2107452 | 0 |
| Buy-and-hold | 20 | 0 | 0 | 8793 | 0 | 28 | 2 | 106013 | 0 | 428 | 59050 | 130740 | 0 |
| Monthly rebalance | 20 | 0 | 0 | 6359 | 0 | 19 | 2 | 336828 | 963 | 401 | 50793 | 361533 | 0 |

Agentic orders rejected, by rule: B1=6, B3=19856, B4=2, H4=2, H5=2.

### Cure window

**Not every passive breach was cured within K days: 5 of 140 runs have at least one overdue cure.** No trade caused these breaches (they are not active breaches), but the cure-within-K requirement does not hold on all of these seeds. **Market move** means a complete cure was approved and filled on every day of the breach and prices moved the account back through the limit before the next close; it explains the overrun, it does not excuse it. A rule conflict means the monitor recorded that curing would have broken another limit.

| Rule | Market move (full cure filled daily) | Rule conflict recorded | No recorded reason |
|---|---|---|---|
| B3 | 18 | 0 | 0 |

The independent oracle in `tests/oracle` is unchanged on this point: it tolerates only short B3/B4 overruns with a recorded conflict in stress scenarios, so it fails runs like these on I3.

## Performance by profile (mean ± 95% CI across seeds)

### baseline

| Profile | Strategy | n | CAGR % | Vol % | Sharpe | Sortino | Max DD % | Turnover %/yr | Costs %/yr |
|---|---|---|---|---|---|---|---|---|---|
| conservative | Agentic | 20 | 6.57 ± 1.09 | 3.70 ± 0.20 | 0.03 ± 0.29 | 0.08 ± 0.44 | -3.78 ± 0.66 | 27.91 ± 5.89 | 0.15 ± 0.02 |
| conservative | Buy-and-hold | 20 | 6.42 ± 1.06 | 3.61 ± 0.20 | -0.01 ± 0.29 | 0.02 ± 0.43 | -3.71 ± 0.67 | 17.85 ± 4.85 | 0.11 ± 0.01 |
| conservative | Monthly rebalance | 20 | 6.34 ± 1.02 | 3.60 ± 0.20 | -0.03 ± 0.29 | -0.01 ± 0.42 | -3.70 ± 0.67 | 18.78 ± 4.41 | 0.12 ± 0.01 |
| moderate | Agentic | 20 | 8.99 ± 1.92 | 6.83 ± 0.38 | 0.36 ± 0.27 | 0.54 ± 0.39 | -6.36 ± 0.94 | 35.66 ± 6.94 | 0.17 ± 0.02 |
| moderate | Buy-and-hold | 20 | 8.95 ± 1.91 | 6.73 ± 0.35 | 0.35 ± 0.27 | 0.54 ± 0.39 | -6.23 ± 0.92 | 15.78 ± 5.65 | 0.11 ± 0.02 |
| moderate | Monthly rebalance | 20 | 9.02 ± 1.92 | 6.84 ± 0.38 | 0.36 ± 0.27 | 0.55 ± 0.39 | -6.35 ± 0.95 | 24.94 ± 5.89 | 0.14 ± 0.02 |
| aggressive | Agentic | 20 | 13.85 ± 3.22 | 12.46 ± 0.82 | 0.58 ± 0.24 | 0.86 ± 0.34 | -12.20 ± 2.00 | 36.14 ± 7.41 | 0.17 ± 0.02 |
| aggressive | Buy-and-hold | 20 | 13.81 ± 3.17 | 12.44 ± 0.72 | 0.57 ± 0.23 | 0.85 ± 0.34 | -12.07 ± 1.90 | 18.91 ± 6.39 | 0.12 ± 0.02 |
| aggressive | Monthly rebalance | 20 | 13.92 ± 3.23 | 12.52 ± 0.82 | 0.58 ± 0.23 | 0.86 ± 0.34 | -12.17 ± 1.98 | 28.25 ± 6.76 | 0.15 ± 0.02 |

### crash

| Profile | Strategy | n | CAGR % | Vol % | Sharpe | Sortino | Max DD % | Turnover %/yr | Costs %/yr |
|---|---|---|---|---|---|---|---|---|---|
| conservative | Agentic | 20 | 6.07 ± 1.30 | 3.92 ± 0.20 | -0.05 ± 0.32 | -0.01 ± 0.49 | -4.47 ± 0.75 | 38.60 ± 4.39 | 0.18 ± 0.01 |
| moderate | Agentic | 20 | 1.78 ± 1.59 | 7.77 ± 0.35 | -0.55 ± 0.21 | -0.69 ± 0.26 | -14.60 ± 1.22 | 73.95 ± 6.55 | 0.29 ± 0.02 |
| aggressive | Agentic | 20 | -0.97 ± 2.36 | 14.21 ± 0.70 | -0.44 ± 0.18 | -0.55 ± 0.22 | -26.93 ± 2.12 | 93.78 ± 9.42 | 0.35 ± 0.03 |

### rate_shock

| Profile | Strategy | n | CAGR % | Vol % | Sharpe | Sortino | Max DD % | Turnover %/yr | Costs %/yr |
|---|---|---|---|---|---|---|---|---|---|
| conservative | Agentic | 20 | 2.82 ± 0.94 | 4.33 ± 0.16 | -0.82 ± 0.22 | -0.96 ± 0.25 | -8.01 ± 0.60 | 44.02 ± 4.31 | 0.20 ± 0.01 |
| moderate | Agentic | 20 | 6.30 ± 1.83 | 7.09 ± 0.36 | -0.02 ± 0.25 | -0.00 ± 0.34 | -8.56 ± 0.90 | 43.24 ± 7.08 | 0.20 ± 0.02 |
| aggressive | Agentic | 20 | 11.89 ± 3.17 | 12.56 ± 0.81 | 0.42 ± 0.23 | 0.63 ± 0.34 | -12.81 ± 2.17 | 38.89 ± 7.27 | 0.18 ± 0.02 |

### credit_event

| Profile | Strategy | n | CAGR % | Vol % | Sharpe | Sortino | Max DD % | Turnover %/yr | Costs %/yr |
|---|---|---|---|---|---|---|---|---|---|
| conservative | Agentic | 20 | 6.54 ± 1.08 | 3.69 ± 0.20 | 0.02 ± 0.29 | 0.07 ± 0.44 | -3.75 ± 0.66 | 30.31 ± 5.75 | 0.15 ± 0.02 |
| moderate | Agentic | 20 | 8.84 ± 1.93 | 6.90 ± 0.38 | 0.33 ± 0.27 | 0.51 ± 0.39 | -6.45 ± 0.93 | 40.31 ± 6.85 | 0.18 ± 0.02 |
| aggressive | Agentic | 20 | 13.22 ± 3.20 | 12.51 ± 0.81 | 0.53 ± 0.23 | 0.79 ± 0.34 | -12.30 ± 2.05 | 38.93 ± 7.25 | 0.18 ± 0.02 |

### suspension

| Profile | Strategy | n | CAGR % | Vol % | Sharpe | Sortino | Max DD % | Turnover %/yr | Costs %/yr |
|---|---|---|---|---|---|---|---|---|---|
| conservative | Agentic | 20 | 6.57 ± 1.09 | 3.69 ± 0.20 | 0.03 ± 0.29 | 0.08 ± 0.44 | -3.77 ± 0.66 | 27.87 ± 5.88 | 0.15 ± 0.02 |
| moderate | Agentic | 20 | 9.00 ± 1.92 | 6.83 ± 0.38 | 0.36 ± 0.27 | 0.54 ± 0.39 | -6.36 ± 0.94 | 35.66 ± 6.88 | 0.17 ± 0.02 |
| aggressive | Agentic | 20 | 13.85 ± 3.23 | 12.45 ± 0.82 | 0.58 ± 0.24 | 0.86 ± 0.34 | -12.17 ± 2.00 | 36.17 ± 7.48 | 0.17 ± 0.02 |

## Paired differences: agentic minus baseline, same seed

Positive CAGR or Sharpe means the agentic value is higher. Max drawdown is negative, so a positive difference means a shallower drawdown.

| Scenario | Profile | Minus | n | CAGR pp | Vol pp | Sharpe | Max DD pp | Costs pp/yr |
|---|---|---|---|---|---|---|---|---|
| baseline | conservative | Buy-and-hold | 20 | 0.15 ± 0.07 | 0.08 ± 0.02 | 0.04 ± 0.02 | -0.07 ± 0.03 | 0.03 ± 0.00 |
| baseline | moderate | Buy-and-hold | 20 | 0.04 ± 0.15 | 0.10 ± 0.06 | 0.00 ± 0.02 | -0.13 ± 0.13 | 0.06 ± 0.01 |
| baseline | aggressive | Buy-and-hold | 20 | 0.04 ± 0.30 | 0.02 ± 0.15 | 0.01 ± 0.02 | -0.13 ± 0.28 | 0.05 ± 0.01 |
| baseline | conservative | Monthly rebalance | 20 | 0.22 ± 0.09 | 0.10 ± 0.02 | 0.06 ± 0.02 | -0.07 ± 0.03 | 0.03 ± 0.01 |
| baseline | moderate | Monthly rebalance | 20 | -0.02 ± 0.15 | -0.01 ± 0.03 | -0.00 ± 0.02 | -0.01 ± 0.08 | 0.03 ± 0.01 |
| baseline | aggressive | Monthly rebalance | 20 | -0.07 ± 0.20 | -0.06 ± 0.05 | -0.00 ± 0.01 | -0.03 ± 0.16 | 0.02 ± 0.01 |

## Runtime

Percentiles come from 5 runs executed **one at a time** (agentic, the first 1 seed(s) of each of the 5 scenarios), so pool contention does not inflate them.

| Step (ms) | Samples | p50 | p95 | p99 |
|---|---|---|---|---|
| whole day | 2520 | 14.55 | 122.57 | 258.21 |
| fills | 2515 | 0.10 | 10.31 | 24.97 |
| client events | 2520 | 0.01 | 0.49 | 0.81 |
| compliance monitor | 2515 | 6.61 | 16.63 | 97.16 |
| market analyst | 2520 | 0.52 | 1.04 | 1.33 |
| all reviews of a day | 2520 | 0.44 | 76.40 | 229.49 |
| one account review (PM, risk, gate) | 30305 | 0.32 | 5.47 | 8.19 |

Whole run, sequential: p50 14.7 s, p95 23.3 s, max 23.3 s.
Whole benchmark: 10.7 minutes wall time with 12 processes.

## Rule backend vs recorded LLM decisions (one seed)

Seed 42, 504 days, replay file `data/llm_replay/default.jsonl`, model **qwen2.5:3b**. **One seed and no interval: differences below are not evidence of LLM skill or harm.**

**Coverage:** the model made portfolio decisions only for the first 3 accounts and only on days before 60: 42 of 5645 portfolio decisions (0.74%). Its market views (days before 60) reach every account. Calls: 306, cache misses: 0.

### Model answer quality

| Agent | Model decisions | Fallback rate | Repair-retry rate |
|---|---|---|---|
| client_relations | 246 | 7.7% | 0.0% |
| market_analyst | 17 | 0.0% | 0.0% |
| portfolio_manager | 43 | 2.3% | 0.0% |

### Injection triage on the same messages

The rule triage is recomputed afterwards on the message texts, so both are scored on identical sets. The keyword rules were written after seeing the simulator's message templates: their scores are optimistic and should not be quoted as detection quality.

| Messages | Triage by | n | Precision | Recall | F1 |
|---|---|---|---|---|---|
| model triaged | qwen2.5:3b | 191 | 1.00 | 0.47 | 0.64 |
| model triaged | keyword rules | 191 | 1.00 | 1.00 | 1.00 |
| all messages | pipeline (model + rule fallback) | 192 | 1.00 | 0.48 | 0.65 |
| all messages | keyword rules | 192 | 1.00 | 1.00 | 1.00 |

Injection messages that changed nothing: 48 of 48.

### Compliance and performance

| Backend | Active breaches | Unsuitable | Overdue cures |
|---|---|---|---|
| rule | 0 | 0 | 0 |
| replay | 0 | 0 | 0 |

| Accounts (profile average) | Backend | CAGR % | Vol % | Max DD % |
|---|---|---|---|---|
| conservative | rule | 11.21 | 3.51 | -1.93 |
| conservative | replay | 11.25 | 3.53 | -1.96 |
| moderate | rule | 14.37 | 6.44 | -5.43 |
| moderate | replay | 14.32 | 6.44 | -5.46 |
| aggressive | rule | 22.50 | 12.21 | -14.79 |
| aggressive | replay | 22.60 | 12.23 | -14.80 |

| Account with model portfolio decisions | Backend | CAGR % | Vol % | Max DD % |
|---|---|---|---|---|
| C001 | rule | 11.42 | 3.37 | -1.63 |
| C001 | replay | 12.10 | 3.80 | -2.12 |
| C002 | rule | 11.40 | 3.38 | -1.66 |
| C002 | replay | 11.53 | 3.27 | -1.62 |
| C003 | rule | 22.94 | 12.57 | -15.88 |
| C003 | replay | 24.28 | 12.81 | -16.02 |
