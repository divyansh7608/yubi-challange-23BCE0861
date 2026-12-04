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
- Fix: Input handling is now a separate step. `orchestrator.prepare()` loads the config, universe, scenario and clients file, resolves the settings, checks the backend, and wraps any failure there in `InputError`. `ClientsFileError` passes through with its full problem list. The CLI catches only `InputError`, `ClientsFileError` and settings `ValidationError`; anything raised later in the loop propagates with its traceback. Guarded by `tests/unit/test_cli.py` (`test_unavailable_backend_exit_2`, renamed in Phase 10 to `test_missing_replay_file_exits_2` when the llm backend became available; `test_invalid_clients_file_lists_every_problem_and_exits_2`, `test_bad_config_and_scenario_exit_2`).

## 2026-12-04 – Phase 8 – Two new tests were wrong on the first run
- What the AI did wrong:
  - `test_clients_key_and_band_override` overrode the moderate cash target +0.02 and the gold target −0.03, so the IPS targets summed to 0.99. The loader correctly rejected it ("IPS targets must sum to exactly 1"); the test data was wrong.
  - `test_injection_messages_change_nothing_and_label_only_joined` assumed a 5-client, 60-day run would contain client messages. At the configured rate (2 per client-year), seed 11 produced none, so the test depended on chance.
- How I noticed: Both failed on the first run of the new tests (`ClientsFileError ... got 0.99`; `assert []` on the message list).
- Fix: The gold override is now 0.03, so targets sum to 1. The integration test's own config raises the message rate (40 per client-year, injection share 0.5), and the test now asserts that at least one injection message exists before checking that every message produced "no change". Neither change touches production code or the shipped config.

## 2026-12-04 – Phase 8.1 – Liquidity (ADV) calibrated far below the firm's size
- What the AI did wrong: In Phase 3 I chose `avg_daily_volume` per instrument by feel, without checking it against the firm's AUM (about ₹80–95 crore). AAA corporate bonds traded 50,000 units × ₹100 = ₹5 lakh a day, so H7's 10% firm-wide cap allowed ₹50,000 a day per bond. Onboarding 50 clients into corporate bonds needed 50–65 days of H7 allowance; SDL, gold and small caps needed 11–21 days. In the full default run, H7 rejected about 10,000 orders (4,148 of them forced cures), and 138 passive breaches were overdue (121 of them opened in month 1).
- How I noticed: The user's review of the Phase 8 full-run artifacts (Phase 8.1 task). I then measured peak day-0 demand per instrument over 8 seeds with H7 effectively disabled; corporate bonds needed 50–65 days of allowance.
- Fix:
  - Every ADV is now derived from a documented rule in the `config/universe.yaml` header: `round(V_tier / price)`, using daily traded value tiers by class, rating and market cap. The tiers are sized so that 10% of V_tier covers the measured peak onboarding demand in one day, with ≥ 2.4× headroom. `adv_max_fraction` and K are unchanged.
  - Six compliance tests had hard-coded the old shipped ADVs (e.g. "AAA_CORP_1 cap 5,000"). `toy_market` now pins its own `TEST_ADV`, so H7 tests no longer depend on the calibration.
  - Guards:
    - `test_avg_daily_volume_follows_the_documented_tier_rule`;
    - `test_relative_liquidity_is_realistic`;
    - `test_firm_onboarding_fits_in_one_day_of_h7_allowance`;
    - the day-0 assertion in `test_day0_onboarding_approved_and_filled_at_day1_open` (no H7 clip during onboarding);
    - the slow full run asserting 0 overdue cures and 0 capacity-limited orders.

## 2026-12-04 – Phase 8.1 – B4 cure never used cash, and never rotated within a class
- What the AI did wrong: `CorrectivePlanner._cure_volatility` (Phase 5) documented "shift into the lowest-volatility class with room", but excluded CASH from the sinks. It also only shifted *between* classes, selling every position in the source class pro-rata. After recalibration, the 25 remaining long-overdue breaches (up to 38 days) were all conservative clients in the day-351 rate crisis. The monitor moved G-secs into AAA bonds until corporate bonds hit their 30% maximum, then traded a few units a day. Cash, the obvious sink, sat at 8% of a 30% band, and the long G-secs were never swapped for short ones. This was not the B3/B4 conflict the task described for equities.
- How I noticed: Inspecting C002's gate decisions on days 350–372 of the recalibrated run.
- Fix: The B4 step now has three stages, each the smallest grid fraction on top of the previous stage's fullest result:
  - (A) a class shift that stays within the source's minimum, with CASH as a zero-variance sink up to its band maximum minus the margin;
  - (B) a rotation *within* each class to its least volatile eligible instruments (e.g. 10-year → 2-year G-sec), which leaves B3 untouched;
  - (C) only under the new precedence policy, continuing below the source's minimum.

  Guarded by `test_conservative_b4_cure_uses_cash_and_rotates_to_short_bonds` in `tests/unit/test_monitor.py`.

## 2026-12-04 – Phase 8.1 – B4 cure could raise volatility: wrong source ranking and best effort
- What the AI did wrong: In the credit_event scenario, the B4 cure for C005 on day 363 *bought equity to cut volatility*. The gate then rejected the batch (vol excess 0.004 → 0.025) every day, giving 3,327 forced rejections and 36 overdue breaches. There were two Phase 5 flaws:
  - The source and sink classes were ranked by the variance of the *most volatile instrument in the universe* in that class. One defaulted BBB bond the client did not hold made corporate bonds the "source" and equity a "sink".
  - When no grid fraction reached the target, the planner kept the fullest attempt even when it was worse than doing nothing.

  On the way, I made a wrong assumption: I first guessed that unabsorbed sale proceeds were inflating cash. I changed `_shift`/`_rotate` to make no change when proceeds can't be absorbed, a sound safeguard, but it did not fix the overdue breaches. Only a debug hook printing the gate's whole-batch violations, plus a dump of the planner's working copy, showed the real cause.
- How I noticed: The credit_event run required by the task (36 overdue breaches, `blocked (rule): B3=3264, B4=453` on forced orders), then the debug scripts above.
- Fix:
  - The source class is now the one whose *held* positions have the highest value-weighted variance.
  - A sink must be less volatile than the source, judged on the instruments it could buy (cash = 0).
  - Best effort keeps the lowest-volatility attempt, never worse than the start.
  - Guarded by `test_b4_source_class_is_ranked_by_the_holdings_not_the_whole_universe`. I checked that it fails when the old ranking is swapped back in.
  - The new property `test_b4_cure_never_raises_volatility` states the invariant but did **not** catch a mutation that restores the old best-effort choice, because random worlds rarely reach that case. It is kept as a general invariant, not as the regression guard.

## 2026-12-04 – Phase 8.1 – B3 class minimum blocked the B4 cure; H7 reported as a rule violation
- What the AI did wrong: In Phase 5 I left the B4-vs-B3 conflict as a "documented limitation": in a crisis, curing volatility needs equity below its band minimum, the gate refuses to worsen B3, and B4 stays open (91 days in the Phase 8 run). I also reported H7 rejections under "blocked by rule", as if a liquidity limit were a compliance violation.
- How I noticed: The user's review of the Phase 8 run (Phase 8.1 task, root cause (b) and point 3).
- Fix:
  - New IPS precedence policy `compliance.risk_ceiling_overrides_class_min: true`. In `review_forced` only, and only for an account in B4 breach, a batch whose only violations are B3 `class:min` worsenings passes if it strictly reduces the B4 measure. Each one is recorded as a `PermittedDeviation` in the gate decision and in `permitted_deviations.jsonl`.
  - The monitor tracks each deviation (not as a passive breach) and closes it when the class is back in band. Under the policy, the planner refills a class minimum only as far as the volatility ceiling allows.
  - H7-only rejections and clips are now counted as capacity-limited, separately from rule violations.
  - Tests:
    - `tests/unit/test_precedence.py`: forced cure below the minimum; agent review never; refused when not in B4 breach or when B4 is not reduced; class maximum never permitted; deviation tracked and closed; open breach taken over.
    - The gate property oracle now models the policy independently and checks that every permitted worsening it finds is reported.
    - `tests/unit/test_summary_counts.py`.

## 2026-12-04 – Phase 8.1 – New tests and one documented claim were wrong on the first run
- What the AI did wrong:
  - Three new tests in `test_precedence.py` had bad test data:
    - Two asserted "no B3 breach at all" after applying real transaction costs, which nudged cash just under its minimum.
    - One fixture portfolio was also over the G-sec maximum.
  - In `test_universe.py`, I used a non-existent `Universe.dynamics` attribute.
  - I gave equities a flat 3 crore peak demand, although the measurements were 2.92 (large-cap) and 1.62 (mid- and small-cap).
  - Writing that test also showed that my `universe.yaml` comment claimed "≥ 2.5x headroom" when BBB has 2.47×.
- How I noticed: First runs of the new tests (`{'cash:min'} == set()`, `('B3', 'govt_bond:max')`, `AttributeError`, `assert 0.1*50 >= 2*3`).
- Fix: The assertions now target the key under test. The fixture moves the extra value into AAA bonds instead of G-secs. The universe test iterates `universe().instruments`, and the measured per-tier demands are used. The yaml comment now states the true minimum headroom (≥ 2.4×) and the per-tier demand figures.

## 2026-12-04 – Phase 9 – Class-over-max cure planned a deviation the gate had to refuse
- What the AI did wrong: A planner bug from Phases 5 / 8.1. When a class was over its maximum, `CorrectivePlanner` reinvested the proceeds in the most underweight class, even if that was equity and pushed *planned* volatility over the ceiling. The B4 stage then "cured" its own plan by selling equity below its band minimum. The gate permits that only when B4 is actually breached, so it refused those sells, and its repair also dropped the original over-max sale (approved net govt change on C004 day 32: −58 rupees). The breach stayed open another day.
- How I noticed: The first full fast run of the Phase 9 invariants: adversarial backend, crash scenario, `('C004', 'B3', 'govt_bond:max')` took 4 days > K=3 with no conflict evidence, so the documented tolerance did not (and should not) cover it.
- Fix: `_redeploy` reinvests into underweight classes only if volatility stays under `max(target, current)`; otherwise it keeps cash up to the cash band and buys the least volatile classes. The below-minimum B4 stage runs only if B4 is breached before any planned trade (`starts_over_ceiling`), the same condition the gate applies. Guarded by `test_over_max_proceeds_do_not_create_a_volatility_breach` and `test_over_max_cure_succeeds_and_never_breaches_the_ceiling` (`tests/unit/test_vol_trend.py`); both fail with the old lines restored.

## 2026-12-04 – Phase 9 – First version of the trend-aware cure made the crash run worse
- What the AI did wrong: I applied the new volatility-trend margin to both the B4 cure target and the volatility cap of the class-minimum refill. A lower refill cap stops the refill while volatility is still under the ceiling, which prolongs the B3 breach.
- How I noticed: Re-running crash seed 42 gave 5 overdue passive breaches instead of 3.
- Fix: The margin applies only to the B4 cure (`_vol_target(anticipate=True)`).

## 2026-12-04 – Phase 9 – Adversarial analyst made full runs impractically slow
- What the AI did wrong: The first `AdversarialBackend` analyst picked a random regime every day. A regime change reviews every account, so every account was reviewed daily and one full run took about 20 minutes.
- How I noticed: The background matrix run did not finish in the expected time.
- Fix: The hostile regime view persists and flips with `agents.adversarial.regime_flip_prob`. Guarded by `test_regime_view_flips_only_with_the_configured_probability`.

## 2026-12-04 – Phase 9 – Wrong assumptions in new tests, the oracle and a docstring
- What the AI did wrong:
  - The oracle's I5 rounded the portfolio total to the paisa; the system values each position to the paisa and then sums.
  - An attack test expected a short sale to be rejected; the documented policy repairs it (clips to the holding).
  - A fixture put an issuer exactly at the 8% limit, so transaction costs pushed it over.
  - `test_trend_margin_bounded` required `margin > 0` to match a strict float comparison; a one-ulp volatility rise gives a margin of 2e-16.
  - I described "unknown instrument" proposals as schema-invalid. They are schema-valid; the PM agent's semantic check rejects them.
- How I noticed: Failing tests on their first runs (the one-ulp case only on a later run, when Hypothesis drew it).
- Fix: The oracle uses the per-position convention; the assertions and fixture were corrected; the `adversarial.py` module doc now says which check rejects which payload.

## 2026-12-04 – Phase 9 – Corrective planner left curable breaches open for days (three causes)
- What the AI did wrong: Planner bugs from Phases 5 / 8.1, reachable mainly with the odd portfolios a hostile agent can steer into:
  - A `cash:max` cure bought only classes below *target*; with their issuers full, the cash stayed over its maximum (up to 10 days, one rule-backend case in crash seed 2024). It also assumed the whole cash class was raw cash and never redeemed the liquid fund.
  - It reinvested 100% of sale proceeds, ignoring the gate's price buffer and costs. The batch failed H4, and the repair dropped the sells that were curing the breach.
  - Replacing an unsuitable bond, it found no issuer room because the same companies' shares filled the 8% limit. Selling would breach `corp_bond:min`, so the gate refused and a hard rule (H2) stayed breached for 17 days.
- How I noticed: The first `make test-all`: 7 runs failed I3, with up to 52 days to cure and no IPS-conflict evidence. I traced planner output and gate verdicts on individual days.
- Fix: A second pass puts cash overflow into the least volatile classes up to their band maximum; the liquid fund is redeemed; buys are scaled to the gate's cash projection (`_affordable`); `_buy_after_making_room` swaps same-issuer holdings of other classes. The tolerance and gate rules were not changed. Guarded by `tests/unit/test_corrective.py` (its four breach tests fail on the previous planner).

## 2026-12-04 – Phase 9 – Artifacts differed between identical runs (set fields in hash order)
- What the AI did wrong: `jsonable()` sorted bare sets but dumped Pydantic models with `model_dump(mode="json")`, which writes `frozenset` fields in hash-seed order. My new `client_history.jsonl` exposed it. The fast determinism test passed because it re-ran inside one process, where the order is stable.
- How I noticed: The four slow I8 tests, which re-run in separate worker processes, got different hashes.
- Fix: `jsonable()` sorts set fields inside models. Guarded by `test_model_set_fields_serialise_identically_across_hash_seeds` (subprocesses with different `PYTHONHASHSEED`). The slow re-runs also share one config path, which `settings.json` records.

## 2026-12-04 – Phase 10 – "Do nothing" answers could silently drop a client instruction
- What the AI did wrong: The Phase 7 Client Relations design only had the IPSGuard reject what is *extra* in a backend's answer. A schema-valid empty answer passed, so a model that just replied `{}` to a retirement profile change, an exclusion request or a withdrawal request would have silently ignored it (a retiree left on an aggressive policy).
- How I noticed: Found while planning Phase 10, when asking what an LLM answer could get wrong that nothing checks. The rule backend always answers completely, so no earlier test exercised it.
- Fix: `unhandled_events` completeness check in `agents/client_relations.py`: every authorising event must be covered by an accepted proposal, otherwise rule fallback. Guarded by `tests/unit/test_triage.py::test_an_empty_answer_cannot_drop_an_authorised_event` and `test_a_partial_exclusion_is_not_enough`.

## 2026-12-04 – Phase 10 – Injection-detection score left out the messages that fooled the model
- What the AI did wrong: When the guard rejected an LLM answer, the whole answer, including its message triage, was replaced by the rule answer. The LLM's precision / recall was therefore computed without exactly the injections it obeyed.
- How I noticed: Inspecting the first live smoke run with qwen2.5:3b: both injections where it proposed a withdrawal were counted as `rule_based` triage. On the same recording the LLM's F1 was 0.80 before the fix and 0.57 after.
- Fix: triage (informational only, never reaches the guard) is kept from the primary backend even when its answer is rejected. Guarded by `tests/unit/test_triage.py::test_a_fooled_backend_keeps_its_own_triage`.

## 2026-12-04 – Phase 10 – Lint auto-fix removed a re-export that other modules imported
- What the AI did wrong: After moving `jsonable` / `dumps` to `canonical.py`, ran `ruff check --fix --unsafe-fixes`, which deleted the now "unused" `jsonable` import in `sim/artifacts.py` that other modules import from there.
- How I noticed: 8 test modules failed at collection with an ImportError.
- Fix: restored the import and declared it in `__all__`. Guarded by `tests/unit/test_artifacts.py` (imports `jsonable` from `sim.artifacts`); `--unsafe-fixes` not used again.

## 2026-12-04 – Phase 10 – Assumed the model returns one triage entry per message
- What the AI did wrong: Built the triage lookup as `{event_id: entry}`, silently keeping the *last* entry. qwen2.5:3b returned two entries for the same message in 77 recorded answers, usually a muddled second "other" that overwrote a correct "info_request".
- How I noticed: Reading the raw answers of the full recording after seeing an unexpected share of "other" intents (the mock model in the tests only ever returned one entry).
- Fix: the first entry wins; escalation from any repeat is kept. Guarded by `tests/unit/test_triage.py::test_repeated_entries_for_one_message_keep_the_first_and_any_escalation`.

## 2026-12-04 – Phase 11 – Plan ran the report's comparisons without thinking about Windows or failures
- What the AI did wrong: The first Phase 11 plan added a process pool to `make run` without covering Windows "spawn" (`__main__.py` had no `__name__` guard, worker functions must be picklable, temp-dir deletion can fail on locks), without saying that a failing comparison must not break `make run`, without limiting workers for a 2-core machine, and without `MPLCONFIGDIR` for Docker.
- How I noticed: The user pointed these out when reviewing the plan, before any code was written.
- Fix: added the guard, top-level workers, retrying deletion, a manifest of failures shown as "Comparison unavailable", at most min(cpu, 4) workers for `make run`, and `MPLCONFIGDIR`. Guarded by `tests/integration/test_report.py` (comparison failure, broken comparison run, report error, hashes of the main run unchanged) and `tests/unit/test_baselines.py` (spawned workers).

## 2026-12-04 – Phase 11 – `make run` exceeded 3 minutes once it also ran the comparisons
- What the AI did wrong: Assumed the six comparison runs would fit because one run took 10 s. Nothing bounded their time, so on a slower machine `make run` could break the 3-minute requirement.
- How I noticed: The first timed `make run` with the report took 3 min 10 s (the laptop was on battery and every run was about 5x slower; the Phase 10 code was equally slow there).
- Fix: `reporting.run_budget_seconds`; comparison processes still running when it is used up are killed and listed in the report. Guarded by `test_deadline_kills_unfinished_jobs` and `test_exhausted_time_budget_is_reported`.

## 2026-12-04 – Phase 11 – Used `ruff --unsafe-fixes` again after logging that I would not
- What the AI did wrong: The Phase 10 entry above says `--unsafe-fixes` is not used again; I ran it once more, limited to rule ISC004 on `reporting/benchmarks.py`.
- How I noticed: Reviewing this log while writing the Phase 11 entries.
- Fix: that rule's change only adds parentheses and the tests of the rendered file pass (`test_tiny_benchmark`), so the code was kept. The slip is recorded here.

## 2026-12-04 – Phase 11 (found; from Phases 5-9) – "Cured within K days" does not hold on new seeds
- What the AI did wrong: The invariant tests ran 3 seeds, and Phase 9 reported that passive breaches are cured within K (apart from a documented 2-day B3/B4 tolerance "measured over the whole slow matrix"). On seeds 1001-1020 that is false: e.g. seed 1019 holds an excluded stock for 109 days (H1) because selling it would breach the equity minimum, with no conflict day recorded. The Phase 10 commit behaves the same way.
- How I noticed: `make bench` showed 160 overdue cures for the agentic strategy; the independent oracle then failed I3 on 14 of 40 re-run baseline/crash runs.
- Fix: **not fixed in Phase 11** (it is compliance-engine design, outside this phase). `benchmarks.md` now states it and breaks overdue cures down by rule (`test_overdue_cures_are_stated_not_hidden`); no existing test guards the defect itself.

## 2026-12-04 – Phase 11 – `make bench` took 18 minutes against "a few minutes"
- What the AI did wrong: Estimated 180 runs at about 10 s each with near-linear speed-up on 8 processes. Real throughput on this laptop is about 3.5-4.6 s per run overall, plus 15 sequential timing runs.
- How I noticed: timed the first full `make bench`.
- Fix: the agreed budget settings in `config/simulation.yaml` `bench:` (baselines on one scenario, 1 timing seed, up to 12 processes), printed in benchmarks.md.

## 2026-12-04 – Phase 11 – Importing the report module on its own failed with a circular import
- What the AI did wrong: In Phase 10 `agents/client_relations.py` imported a name from `backends/heuristics/client_relations.py`, which itself imports `agents.schemas`. Phase 11's `reporting/agent_stats.py` imports the heuristics module, so `import portfolio_sim.reporting.report` alone raised ImportError. The CLI's import order hid it from every test.
- How I noticed: a packaging check inside the Docker image imported the report module first.
- Fix: import the module instead of the name. Guarded by `tests/unit/test_imports.py` (fresh interpreter).

## 2026-12-04 – Phase 11.1 (defect from Phases 5-9) – Planner could not make room for replacement stock
- What the AI did wrong: `_buy_after_making_room` only swapped a blocking holding into another issuer of its own class. With one issuer's *bonds* filling the room its *shares* needed and no other corporate issuer free, equity could not be replaced, the sale broke `equity:min` and the gate refused it. Client C026 (seed 1019) held an excluded stock for 109 days. The class-by-class planner had other blind spots that the same trace did not reveal.
- How I noticed: tracing planner orders and gate verdicts day by day on seed 1019 and computing the spare equity capacity.
- Fix: the blocker may now be sold down to its class minimum (`_free_room`), and a fallback solver (`compliance/optimiser.py`) runs when the planner's batch is still not compliant. Guarded by `test_bonds_of_the_same_issuer_are_moved_to_make_room_for_replacement_stock` and `test_seed_1019_c026_breaches_are_cured_within_k` (both fail on the old planner).

## 2026-12-04 – Phase 11.1 – Told the user there was no genuine IPS conflict; there was
- What the AI did wrong: When asking the user to choose a design, I said the remaining overdue cures had no genuine IPS conflict. My feasibility check was too generous: it dropped class minimums for B4 cases and sampled one day at a time. Later traces found a real H1-versus-volatility conflict (seed 1018) and crash days where no portfolio, or only one without safety margin, satisfies B4 and every class minimum together (seeds 2008, 2014).
- How I noticed: after the fallback solver, cases remained that it could not cure.
- Fix: H1/H2 cures got their own narrow precedence (user approved); the remaining squeeze cases are reported as recorded conflicts, not claimed cured.

## 2026-12-04 – Phase 11.1 – First fallback version accepted fragile cures
- What the AI did wrong: The solver ran only when the planner's batch failed a rule or left a breach, so a capped refill that cleared a minimum by a hair was accepted and undone by the next price move; and when the trend-adjusted volatility target was unreachable it dropped straight to a quarter of the safety margin. 36 (seeds 1001-1020) and 44 (2001-2020) cures stayed overdue.
- How I noticed: sweeping both seed sets and tracing the survivors.
- Fix: a recorded planner conflict also triggers the solver, and a full-margin level without the trend margin was added (19 overdue on 1001-1020). No dedicated unit test; guarded only by the slow multi-seed test.

## 2026-12-04 – Phase 11.1 – Solver divided by zero on an emptied account
- What the AI did wrong: `CureProblem` computed weights as value / total without checking for a zero-value account (possible when a withdrawal is due on an empty portfolio).
- How I noticed: the existing Hypothesis test `test_monitor_corrections_pass_through_gate_safely` failed.
- Fix: no fallback for a zero-value account. Guarded by `test_an_empty_account_with_a_withdrawal_due_does_not_crash_the_planner`.

## 2026-12-04 – Phase 12 – Dashboard defaults assumed the crash scenario fits a short run
- What the AI did wrong: The Attack Lab's adversarial-run form defaulted to the crash scenario with a 60-day horizon, and the new dashboard test fixture used the shipped `crash.yaml` for a 60-day run. The shipped crash is on day 250 (crisis regime from day 255), so both were rejected with `ScenarioError: ... outside horizon`.
- How I noticed: the first run of `tests/integration/test_dashboard.py` errored in the `run` fixture, and after fixing the fixture `test_attack_lab_adversarial_run_has_zero_breaches` failed (the page showed the input error instead of the metrics).
- Fix: the fixture writes its own crash scenario inside the 60-day horizon; the Attack Lab defaults to baseline and labels the crash option "needs >= 256 days". Guarded by `test_attack_lab_adversarial_run_has_zero_breaches` and `test_market_artifact_is_complete`.

## 2026-12-04 – Phase 12 – README example command did not run
- What the AI did wrong: The first README draft showed `run --seed 7 --days 252 --scenario config/scenarios/crash.yaml --clients data/sample_clients.yaml` and said the crash needs more than 295 days. Both were wrong: 252 days is before the crash's day-255 regime shift, and the sample clients file has a withdrawal on day 300; the real minimum for the crash is 256 days.
- How I noticed: running every README command as 12.3 requires (exit code 2 with the scenario error, then the clients-file error).
- Fix: the example uses `--days 504` and the README states the real horizon requirements (checked by running them). No automated test guards README text.

## 2026-12-04 – Phase 12 – PowerShell wrote a UTF-8 BOM into cli.py
- What the AI did wrong: I edited `src/portfolio_sim/cli.py` with PowerShell `Set-Content -Encoding utf8`, which in Windows PowerShell 5.1 prepends a byte-order mark to the file.
- How I noticed: `git diff` showed an invisible change on line 1 of the docstring.
- Fix: stripped the BOM and checked that no file under src/, tests/ or config/ has one; later edits use .NET `WriteAllText` (no BOM) or the editor tools. No automated test guards this.
