# Problem 5 – Autonomous Portfolio Management System

**Candidate Name:** Divyansh Agrawal
**Institution & Roll Identifier:** VIT | 23BCE0861
**GitHub Repository Link:** (https://github.com/divyansh7608/yubi-challange-23BCE0861.git)
**Target Commit Hash:** b73650b342812817101306dc710f744cd115aa0d

## 1. Problem Definition
A multi-agent system manages 50 simulated client accounts for 504 trading days under per-client Investment Policy Statements (IPS): hard rules (exclusions, suitability, liquidity) and allocation/risk/turnover bands. Required: zero active breaches and unsuitable trades through deposits, withdrawals, profile changes, stress, downgrades and adversarial messages.

## 2. Solution Approach
User flow: supply clients file, seed, scenario → `make run` (offline, about 1 minute) → open `reports/report.html`.
1. Daily, Market Analyst → Portfolio Manager → Risk Officer propose orders per client.
2. A deterministic ComplianceGate approves, repairs or rejects; only its approvals reach execution, which fills at the next open.
3. A Compliance Monitor detects passive breaches (drift, downgrades) and forces cures.

Trade-off: agents only *propose*, code *disposes*, so safety never depends on an LLM. The default backend is rule-based (offline); a local LLM (Ollama) is pluggable, with recorded replay.

## 3. User Interface
Static `report.html` (compliance, baselines, curves, blocked orders, cure times, scenarios) plus a Streamlit dashboard (uploads, client explorer, audit trail, attack lab). 

## 4. System Architecture & Technical Approach
Rules reduce to measures m(x) over holdings; the gate checks the whole batch (sells before buys, two cash projections) and never creates or worsens a breach: m(after) ≤ m(before). Repair is greedy order scaling with binary search (feasible quantities form an interval). Money is `Decimal`; decisions at day t use data ≤ t; one seed drives all randomness. Execution consumes one verified approval per order. Gate, monitor, risk officer and ledger make no LLM calls.

## 5. Invariants, Concurrency & Edge Conditions
An independent oracle recomputes ten invariants from run artifacts without gate code: no active breach or unsuitable buy, non-negative cash/holdings, ledger conservation, one approval per trade, fills at t+1, determinism, injections never change IPS. Edge cases: four stress scenarios, a hostile backend (57,000 orders blocked), 48 injections, empty LLM answers, forced-flag spoofing.
**Active vs passive:** active breaches (caused by a trade) must be zero; passive ones (drift) are cured by the monitor within K=3 days.
**Cure window:** the benchmark first showed cures up to 112 days (an excluded stock kept because selling breached an equity minimum). After a planner fix and fallback solver (forced H1/H2 cures may take that asset class below its minimum, recorded as a permitted deviation, as the B4 ceiling already could), 18 of 45,632 agentic passive breaches exceed K=3 (5 of 100 runs) exceed K=3, all crash-scenario B3 equity-minimum breaches, cured in 4–5 days after further price falls re-breached them.

## 6. Empirical Benchmarks
Environment: Windows 11, 20 cores, Python 3.12, simulated market, 504 days, 50 clients, seeds 1001–1020, 6.5% risk-free rate, time-weighted net returns. Mean ± 95% CI (agentic, baseline scenario):

| Profile | CAGR % | Vol % | Sharpe | Max DD % |
|---|---|---|---|---|
| Conservative | 6.57±1.09 | 3.70±0.20 | 0.03±0.29 | −3.78±0.66 |
| Moderate | 8.99±1.92 | 6.83±0.38 | 0.36±0.27 | −6.36±0.94 |
| Aggressive | 13.85±3.22 | 12.46±0.82 | 0.58±0.24 | −12.20±2.00 |

Baselines (buy-and-hold, monthly rebalance) use the same gate, monitor and engine; performance is indistinguishable and the agentic system trades more (turnover 28–36% vs 16–19%). Crash: aggressive CAGR −0.97%, drawdown −26.9%. Over 140 runs: 0 active breaches and unsuitable trades. Simulated day p50 14.6 ms, p99 258 ms; `make run` about 1 minute offline.
LLM (qwen2.5:3b, replay, seed 42): 306 calls; fallbacks 7.7% client relations, 0% analyst, 2.3% PM. It made only 42 of 5,646 portfolio decisions, so no claim about LLM skill. Injection triage on 191 messages: precision 1.00, recall 0.47, F1 0.64; all 48 injections were harmless.

## 7. Trade-Off Analysis & Scalability Limits
Trade-offs: determinism and a rule-based default over LLM autonomy; sequential firm-wide liquidity (H7) over parallelism. At 10× accounts the review loop and monitor scan grow linearly and H7 blocks naive parallelism. Remedy: shard accounts with firm-level liquidity pre-allocation, incremental monitor scans, batched LLM calls.

## 8. AI Assistance Audit Log
Tools: Claude Code (Sonnet 5.5) wrote the code; Claude chat planned and reviewed phases; Ollama qwen2.5:3b is a runtime agent model. Full log: `AI_LOG.md`.
- **Spoofable forced flag:** any proposal could set `forced=True` to skip a rule. Fix: separate `review()`/`review_forced()`; G6 rejects forced agent orders.
- **Nondeterministic artifacts:** set fields serialised in hash order; same-process tests passed, subprocess tests with different `PYTHONHASHSEED` exposed it; fixed by sorting.
- **Silent instruction drop:** a schema-valid empty LLM answer ignored a retirement profile change; added a completeness check.
- **Over-claimed cure guarantee:** 3 seeds suggested cures within K; the 20-seed benchmark and oracle disproved it (planner could not make room for replacement stock). Fixed with a fallback solver, checked on unseen seeds.
