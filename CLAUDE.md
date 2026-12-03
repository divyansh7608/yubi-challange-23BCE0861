# CLAUDE.md — Rules for this repository

Project: Yubi Challenge Problem 5 — multi-agent autonomous portfolio management (50 accounts, 2 simulated years, zero compliance breaches). Full design in BUILD_PLAN.md — read it before any task and follow its phase instructions.

## Non-negotiables
- Python 3.12, managed with uv. Every dependency pinned in pyproject.toml + uv.lock. Never add an unpinned or unnecessary dependency.
- `make run` must work with NO API key, NO network, and finish in < 3 minutes (default backend = rule-based).
- Agents only PROPOSE orders. Only the execution engine trades, and it accepts only ApprovedOrder objects issued by the ComplianceGate. Never add any path that bypasses the gate.
- The compliance gate, monitor, risk officer, execution and ledger are deterministic plain code — never call an LLM from them.
- All agent/LLM outputs are Pydantic models; invalid output → fallback + log, never crash.
- Ledger cash uses Decimal. No look-ahead: decisions at day t use data ≤ t; fills at t+1 open.
- All randomness flows from an explicit seed. Same seed + backend ⇒ identical results.
- No hardcoded decisions, lookup tables or logic tuned to a specific seed.

## Code style
- Small modules, type hints everywhere, docstrings on public functions, no global mutable state.
- Config in config/*.yaml, not magic numbers in code.
- Never commit .env or API keys.

## Testing
- Every new module gets unit tests; rules and invariants also get Hypothesis property tests.
- Long multi-seed tests marked `@pytest.mark.slow`.
- Run `make test` (and `make lint`) before saying a task is done, and report the results honestly.

## Working style
- Do only the phase requested. If something in BUILD_PLAN.md seems wrong or ambiguous, say so instead of silently changing the design.
- After finishing, summarize what you built and anything I should understand for a live technical defense.
- AI_LOG.md: at the end of every phase, append an entry (using its template) for every REAL mistake you made during the phase — a failing test caused by your own code, a wrong assumption, a plan flaw I pointed out, a bug found by review. Be concrete: what was wrong, how it was noticed, the fix, and the test that now guards it. Never invent or exaggerate entries; if there were none, say so in your summary instead of adding one.
