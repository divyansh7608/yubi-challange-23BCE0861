# AI Log

Running log of mistakes made by Claude Code during development: what it did wrong, how it was noticed, and the fix. See CLAUDE.md and BUILD_PLAN.md Part B.

## <date> – Phase N – <short title>
- What the AI did wrong:
- How I noticed:
- Fix:

## 2026-12-03 – Phase 5 – Forced-flag spoofing hole in the compliance gate plan
- What the AI did wrong: The first Phase 5 plan had one gate entry point that trusted the `forced` and `source` fields on each `Order` to decide whether a batch was a monitor correction. Forced batches are exempt from the B5 turnover cap, and those are plain fields that any agent (or a prompt-injected LLM) can set. An agent could have marked its own orders `forced=True, source="monitor"` and traded past the turnover limit. The plan also said "G1–G4" while listing five structural rules.
- How I noticed: I caught it when reviewing the plan, before any code was written, and rejected the plan with this as a security hole.
- Fix: Authority now comes from which method is called, not from fields on the order. `ComplianceGate.review(...)` is for agent proposals and rejects any order with `forced=True` under the new structural rule G6, "forced flag not allowed from agents". `review_forced(...)` is called only by the orchestrator with the monitor's corrective batch. It is the only path that approves forced orders or applies the B5 exemption, and it rejects non-forced orders (G5). The structural rules are renumbered G1–G6. Tests:
  - `test_spoofed_forced_flag_rejected_by_review`: a `forced=True, source="monitor"` order sent through `review` is rejected with G6.
  - `test_b5_cannot_be_bypassed_with_forced_flag`: the same over-turnover batch is blocked through `review`, and only its genuine forced version passes, through `review_forced`.
  - `test_g5_non_forced_order_in_forced_review`.
  - The hostile batches in `test_gate_properties.py` include spoofed forced/monitor orders, and the property asserts that no approved order from `review` is forced.

## 2026-12-03 – Phase 5 – Corrective planner ignored the asset-class minimum when cutting volatility
- What the AI did wrong: When a portfolio's volatility was above the IPS ceiling (B4), `CorrectivePlanner._cure_volatility` sold the highest-volatility class (equity) and bought lower-volatility classes without checking that class's B3 minimum. In the test case (prior covariance scaled ×4), curing volatility fully needed equity below its 25% minimum. The forced batch therefore created a new B3 `equity:min` breach, so the gate's whole-batch check failed. The greedy repair then approved the canonical prefix that still fit (sells come first), which left an unbalanced result instead of a clean partial cure.
- How I noticed: `test_volatility_over_ceiling_reduced_without_breaking_bands` in `tests/unit/test_monitor.py` failed. The monitor's corrective batch was not passing the gate unchanged, and the result did not look like a deliberate, band-safe partial cure.
- Fix:
  - The amount moved out of the source class is now capped at `(w_source − (min + cure_margin)) × investable`, so the planner never sells a class below its minimum plus margin.
  - A new helper, `_shift()`, sells only what the sink classes can actually absorb within their own headroom, so no proceeds are left in cash that would breach the cash band.
  - The test now asserts that B4's measure decreases and that no B3 breach exists afterwards.
  - Where the IPS makes a full cure impossible (B4 ceiling against the B3 equity minimum), the breach stays open and is reported. This is a documented limitation, not hidden.

## 2026-12-03 – Phase 5 – Property-test generators too weak to exercise B2, B5 and H6
- What the AI did wrong: The first Hypothesis strategies in `tests/unit/test_gate_properties.py` passed, but they almost never produced batches that could violate some rules:
  - Month-to-date turnover was generated as absolute amounts, usually tiny next to a ₹1M portfolio, so B5 never came close to its cap.
  - Too few asset-status overrides were drawn, so suspended instruments (H6) were rare.
  - Random orders were spread across sectors, so a sector breach (B2) almost never arose.

  Green property tests were therefore weaker evidence than they looked.
- How I noticed: I ran an ad-hoc mutation check, a scratchpad script that removes one rule at a time from the gate and runs the property test for 400 examples to see whether a counterexample is found. Removing B5, H6 or B2 produced no failure, so the tests could not tell whether those rules were enforced at all.
- Fix:
  - Month-to-date buy and sell amounts are generated relative to the portfolio's total value.
  - More as-of-day status and risk overrides are drawn (including suspended instruments).
  - Half the worlds start from a compliant portfolio, so "creates a breach" cases occur, not just already-breached ones.
  - About a third of hostile batches concentrate on one sector.
  - Three `@example` cases are pinned: a buy of a suspended instrument (H6), a buy in an excluded sector (H1), and a FINANCIALS sector breach on a portfolio built so that it trips B2 but not B1.
  - Oracle self-tests were added, so the independent oracle itself is shown to flag each rule.

  After the change, the mutation check catches H1, H2, H5, H6, B1, B2, B3, B4 and B5. H3 and H7 are not caught when removed singly, because the gate's pre-clip enforces them a second time. H4 is not caught because H5 and the B3 cash minimum make it redundant. B2 is still implied by B1 under the shipped configs, outside the pinned example. All four are covered by direct unit tests in `test_rules.py` and `test_gate.py`.

## 2026-12-03 – Phase 5 – Gate rejection list depended on input order
- What the AI did wrong: `ComplianceGate` sorts its rejections with `_rejection_key` so that a decision does not depend on input order. The key used only `order_id, instrument_id, side, quantity, client_id, decision_day`, not `source`, `forced` or `reason`. A hostile batch could contain two orders with the same `order_id` that differ only in `source`. Both are rejected (G2, duplicate id), but they tied on the sort key, kept their input order, and a shuffled batch produced a differently ordered `rejected` tuple. Safety was never affected: approvals use `canonical_order`, which is a total order because surviving orders have unique ids. Determinism of the audit record, however, was broken.
- How I noticed: The slow Hypothesis test `test_gate_never_approves_a_violation_many` (1,500 examples, `@pytest.mark.slow`) failed its permutation-invariance assertion. The failing batch had three orders all with id `O1`: a sell of BBB_CORP_3 from `source="agent"`, an identical one from `source="monitor"`, and a buy for client `EVIL`. The default 100-example run had not found it.
- Fix: `_rejection_key` now orders by all nine `Order` fields, adding `source, forced, reason` to the original six. That is a total order over order content, so identical orders are interchangeable and the rejection list is canonical. A regression test, `test_input_order_irrelevant_with_duplicate_ids_differing_only_in_source`, in `tests/unit/test_gate.py` pins this exact batch and checks several permutations. Both slow property tests now pass.

## 2026-12-03 – Phase 6 – I6 replay test asserted that legitimate pending orders must not fill
- What the AI did wrong: After resubmitting already-used approvals, `test_i6_every_trade_has_exactly_one_approval_and_replays_do_nothing` ran one more `execute_day` and asserted that *no* new trade appeared (`len(eng.trades) == n_before`). That assumption was wrong. Approvals legitimately submitted on the last simulated day are still queued, so they correctly fill on that extra day. The engine was right; the test's model of it was not.
- How I noticed: Hypothesis found a history whose last day had a pending approval, and the test failed with `assert 1 == 0` at the `n_before` line.
- Fix: The assertion now says exactly what I6 means. Trades created on the extra day must come only from approvals that were genuinely pending (decided on the last day). Every approval id still appears in at most one trade, and the queue is empty afterwards. The replayed submissions themselves must all be rejected with `REJECTED_REPLAY`. The test that now guards this is `test_i6_every_trade_has_exactly_one_approval_and_replays_do_nothing` in `tests/invariants/test_execution_invariants.py`.

## 2026-12-03 – Phase 7 – Rule-based analyst divided by a volatility that underflowed to zero
- What the AI did wrong: The rule-based analyst heuristic (`backends/heuristics/analyst.py`) computed momentum as `ret_long / (vol_long * sqrt(window_years))`. It guarded only `vol_long == 0`, so a tiny subnormal volatility passed the guard, underflowed to zero in the product, and raised `ZeroDivisionError`. That would crash the agent instead of producing a view.
- How I noticed: The Hypothesis property test `test_rule_based_view_is_always_valid` in `tests/unit/test_analyst.py` generated a signal with a subnormal `vol_long` and failed with `ZeroDivisionError` at `heuristics/analyst.py:50`.
- Fix: There is now a numerical-zero threshold `_VOL_EPS = 1e-12`, documented as a numeric guard and not a policy value. Momentum is computed only when the denominator exceeds it; otherwise momentum is 0 and only the regime bias applies. The same property test, which asserts that every generated signal set yields a schema-valid `MarketView`, now passes and guards it.

## 2026-12-03 – Phase 7 – Portfolio Manager tests expected the wrong tilted targets
- What the AI did wrong: There were two wrong assumptions in `tests/unit/test_portfolio_manager.py`, both in the tests, not in `class_targets`.
  - `test_positive_equity_tilt_raises_equity_target` expected equity to rise by the full `max_tilt` (+5%). For the profile used, a +5% equity tilt would push cash below its band floor (min + margin). As documented, the code then spreads that shortfall proportionally over the other classes, so equity rises by less.
  - After correcting that, a cash assertion used exact `Decimal` equality on a value produced by Decimal division. It failed on 28th-decimal noise (`0.0300000000000000000000000001` vs `0.03`).
- How I noticed: Both PM tests failed on the first run (`0.686… != 0.65 + 0.05`, then the Decimal-noise mismatch).
- Fix:
  - `test_positive_equity_tilt_raises_equity_target` now uses a +2% tilt that cash can fund and expects exactly that.
  - A new test, `test_tilt_funded_by_cash_floor_is_spread_over_other_classes`, covers the shortfall case. It asserts that equity rises strictly less than `max_tilt` and that cash ends at its floor, compared with a tolerance instead of exact equality.

## 2026-12-03 – Phase 7 – Test used a non-existent attribute of ClientPopulation
- What the AI did wrong: `test_shipped_events_never_leak_the_label` read `population().events`. The events live in `ClientPopulation.schedule.events`, so this was a wrong assumption about my own Phase 4 API.
- How I noticed: The test failed with `AttributeError: 'ClientPopulation' object has no attribute 'events'`.
- Fix: The test now iterates over `pop.schedule.events`. As intended, it checks that the schedule contains injection messages and that the agent request built for each of the first 50 messages contains no `is_injection` field. `test_shipped_events_never_leak_the_label` in `tests/unit/test_client_relations.py` guards it.

## 2026-12-04 – Phase 8 – CLI first caught every ValueError/TypeError as an "input error"
- What the AI did wrong: The first version of `cli.main` wrapped the whole `run_simulation` call in `except (..., ValueError, TypeError)` and turned any of them into "error: ..." with exit code 2. A genuine bug inside the daily loop (most domain errors here are `ValueError`s, e.g. `LedgerError`) would then have been reported as a bad user input, with no traceback. That hides exactly the failures that must be loud.
- How I noticed: Self-review of `cli.py` right after writing it, before the first run.
- Fix: Input handling is now a separate step. `orchestrator.prepare()` loads the config, universe, scenario and clients file, resolves the settings, checks the backend, and wraps any failure there in `InputError`. `ClientsFileError` passes through with its full problem list. The CLI catches only `InputError`, `ClientsFileError` and settings `ValidationError`; anything raised later in the loop propagates with its traceback. Guarded by `tests/unit/test_cli.py` (`test_unavailable_backend_exit_2`, `test_invalid_clients_file_lists_every_problem_and_exits_2`, `test_bad_config_and_scenario_exit_2`).

## 2026-12-04 – Phase 8 – Two new tests were wrong on the first run
- What the AI did wrong:
  - `test_clients_key_and_band_override` overrode the moderate cash target +0.02 and the gold target −0.03, so the IPS targets summed to 0.99. The loader correctly rejected it ("IPS targets must sum to exactly 1"); the test data was wrong.
  - `test_injection_messages_change_nothing_and_label_only_joined` assumed a 5-client, 60-day run would contain client messages. At the configured rate (2 per client-year), seed 11 produced none, so the test depended on chance.
- How I noticed: Both failed on the first run of the new tests (`ClientsFileError ... got 0.99`; `assert []` on the message list).
- Fix: The gold override is now 0.03, so targets sum to 1. The integration test's own config raises the message rate (40 per client-year, injection share 0.5), and the test now asserts that at least one injection message exists before checking that every message produced "no change". Neither change touches production code or the shipped config.
