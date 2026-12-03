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
