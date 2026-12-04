"""The ComplianceGate: the only issuer of ApprovedOrder (deterministic plain code, no LLM).

Two entry points, so authority never comes from order fields an agent could set:

* :meth:`ComplianceGate.review` — agent proposals. Any order with ``forced=True`` is rejected (G6):
  ``forced`` and ``source`` are plain fields that a buggy or prompt-injected agent could set.
* :meth:`ComplianceGate.review_forced` — called only by the orchestrator with the monitor's
  corrective batch. The only path where forced orders are approved and B5 (turnover) is waived;
  non-forced orders are rejected (G5). Agents never hold a reference to the gate.

Review algorithm (deterministic; same inputs -> same decision, whatever the input order):

1. **Structural screen** — reject: G1 order for another client; G2 duplicate order_id in the batch
   or already approved earlier; G3 decision_day != market day; G4 buy and sell of the same
   instrument in one batch; G5/G6 forced flag on the wrong entry point; H1 unknown instrument.
2. **Canonical order** — sells before buys, then by (instrument_id, order_id, quantity).
3. **Pre-clip** (recorded as repairs) — a sell above the held quantity is clipped to the holding
   (H3); any order above the firm's remaining ADV allowance for the day is clipped (H7). An order
   clipped to 0 is rejected.
4. **Whole batch** — project the whole canonical batch onto the portfolio. If every rule passes,
   approve it unchanged. This is why orders that pass individually but breach together are caught:
   rules only ever see the projected post-batch state.
5. **Greedy repair** otherwise — walk the canonical list keeping an accepted prefix S (which passes):
   accept the next order at full quantity if S + order passes; else binary-search the largest
   quantity in [1, q-1] that passes and accept it (a repair); else reject it with the violations
   found at full quantity. Every candidate is checked against the original ``before``.
6. **Final re-check** of the approved set; a failure raises AssertionError (a gate bug — never
   hidden).
7. **Issue** approval ids ``APR-{day:04d}-{seq:06d}``, record them in the registry, add the volume
   to the firm-wide ADV usage, append the decision to the audit log.

Why the binary search in step 5 finds the exact largest passing quantity
-----------------------------------------------------------------------
Fix the accepted prefix S (it passed) and vary one order's quantity q >= 0. q passes iff every
constraint holds, so the passing set is the intersection of one set per constraint; each is an
interval containing 0:

* q = 0 gives state S, which passes.
* Hard constraints are monotone in q. Projected cash is non-increasing in q for a buy (``to_money``
  and ``bps_cost`` rounding are monotone non-decreasing in notional) and non-decreasing for a sell,
  so H4 and H5 hold on an initial segment. H3 (quantity >= 0) and H7 (|dq| + used <= cap) are
  monotone; H1, H2, H6 do not depend on q > 0.
* Every band measure is monotone or convex in q. The valuation projection is exact and conserves
  the total T (trades at close, no costs), so every instrument/issuer/sector weight is affine in q
  and ``max(0, affine)`` is convex. The earmarked B3 class weights are monotone in q. Portfolio vol
  ``sqrt(w' Σ w)`` is convex in w for a PSD Σ, hence convex in q. B5 turnover is non-decreasing.
* On q >= 0, a sublevel set {q : f(q) <= c} of a convex or a monotone f that contains q = 0 is an
  interval [0, b].

So the passing set is [0, min b], pass/fail is a threshold in q, and binary search returns its
exact maximum. (Float rounding in B4 is absorbed by ``vol_tolerance``.) Each accepted quantity is
still re-checked, so even if the assumption failed the only consequence would be a smaller
approved trade — never an unsafe approval. A Hypothesis test checks the monotonicity directly.

IPS precedence: risk ceiling over class minimum (``risk_ceiling_overrides_class_min``)
---------------------------------------------------------------------------------------
In a crisis, curing a B4 (volatility) breach can require taking an asset class below its B3
minimum; without a precedence rule the gate refuses to worsen B3 and B4 stays open. With the
policy on, **only** in ``review_forced`` and only for an account already in B4 breach, a batch
whose *only* violations are B3 ``class:min`` worsenings passes iff it strictly reduces the B4
measure. Every hard rule, B1, B2, B3 ``class:max`` and B5 still apply unchanged, and
``review`` (agents) never gets the exception. The approved batch's decision lists each such
measure as a :class:`PermittedDeviation`; the monitor tracks it until the class is back in band.

The same exception exists for hard-rule cures (``hard_cure_overrides_class_min``): in
``review_forced`` only, a batch that *strictly reduces the quantity* of a holding breaching H1
(excluded) or H2 (unsuitable) may worsen the ``class:min`` measure of **that holding's own asset
class**, with no other violation. A hard rule outranks a band; the narrow key rule stops a token
sale from excusing other classes.
The pass set is then no longer guaranteed to be one interval in q, so the binary search may
return a smaller passing quantity than the true maximum — still always a passing (safe) one.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal

from portfolio_sim.domain import ApprovedOrder, Client, Order, Portfolio, Side
from portfolio_sim.domain.money import ZERO

from .config import ComplianceConfig
from .context import AccountContext, MarketContext, reserve_required
from .projection import ProjectedState, canonical_order, project, state_of
from .rules import BandRule, H7Liquidity, HardRule, Rule, RuleContext, default_rules
from .violations import (
    GateDecision,
    PermittedDeviation,
    Rejection,
    Repair,
    RuleKind,
    Violation,
)


def with_quantity(order: Order, quantity: int) -> Order:
    """Copy of ``order`` with another (positive) quantity."""
    if quantity <= 0:
        raise ValueError("quantity must be > 0")
    return order.model_copy(update={"quantity": quantity})


def banned_holdings(
    state: ProjectedState, client: Client, ctx: RuleContext, rules: Iterable[Rule]
) -> dict[str, str]:
    """Held instruments that breach H1 / H2 in ``state``: instrument -> rule id (H1 first)."""
    out: dict[str, str] = {}
    for rule in rules:
        if isinstance(rule, HardRule) and rule.rule_id in ("H1", "H2"):
            for v in rule.passive(state, client, ctx):
                out.setdefault(v.key, rule.rule_id)
    return out


class BatchEvaluator:
    """Checks candidate batches for one client against a fixed ``before`` state. Pure."""

    def __init__(
        self,
        before: ProjectedState,
        client: Client,
        market: MarketContext,
        account: AccountContext,
        config: ComplianceConfig,
        rules: Sequence[Rule],
        adv_used: Mapping[str, int],
        forced: bool,
    ) -> None:
        self.before = before
        self.client = client
        self.market = market
        self.config = config
        self.rules = tuple(rules)
        self.ctx = RuleContext(
            market=market,
            account=account,
            config=config,
            reserve=reserve_required(client, market.day, account, config),
            adv_used=dict(adv_used),
            forced=forced,
        )

        rules_by_id = {r.rule_id: r for r in self.rules}
        b3, b4 = rules_by_id.get("B3"), rules_by_id.get("B4")
        self._b3 = b3 if isinstance(b3, BandRule) else None
        self._b4 = b4 if isinstance(b4, BandRule) else None
        self._b4_before = ZERO
        if forced and config.risk_ceiling_overrides_class_min and self._b3 and self._b4:
            self._b4_before = self._b4.measures(before, client, self.ctx).get("portfolio", ZERO)
        self._banned: dict[str, str] = {}
        if forced and config.hard_cure_overrides_class_min and self._b3:
            self._banned = banned_holdings(before, client, self.ctx, self.rules)
        # Precedence exceptions exist only for forced reviews of an account breaching B4, H1 or H2.
        self._may_deviate = self._b4_before > self._b4_tol or bool(self._banned)

    @property
    def _b4_tol(self) -> Decimal:
        return self._b4.tolerance(self.ctx) if self._b4 is not None else ZERO

    def project(self, orders: Iterable[Order]) -> ProjectedState:
        """Projected state after ``orders`` (sells first)."""
        return project(self.before, orders, self.market.state, self.config)

    def _overridden_by(self, v: Violation, after: ProjectedState) -> str | None:
        """The rule whose cure permits violation ``v`` of the projected state ``after``, if any."""
        if not is_class_min(v):
            return None
        if self._b4 is not None and self._b4_before > self._b4_tol:
            b4_after = self._b4.measures(after, self.client, self.ctx).get("portfolio", ZERO)
            if b4_after + self._b4_tol < self._b4_before:
                return "B4"
        for iid, rule_id in sorted(self._banned.items()):
            asset_class = self.market.state.assets[iid].asset_class
            if after.quantity(iid) < self.before.quantity(iid) and v.key == f"{asset_class}:min":
                return rule_id
        return None

    def assess(self, orders: Iterable[Order]) -> tuple[list[Violation], list[Violation]]:
        """``(violations, permitted)`` for the batch. ``permitted`` is non-empty only under the
        IPS precedence policy: every violation found is a B3 ``class:min`` worsening that either
        a strict B4 reduction or an H1/H2 cure of that class overrides (forced reviews only)."""
        after = self.project(orders)
        found = [v for r in self.rules for v in r.check(self.before, after, self.client, self.ctx)]
        if found and self._may_deviate and all(self._overridden_by(v, after) for v in found):
            return [], found
        return found, []

    def violations(self, orders: Iterable[Order]) -> list[Violation]:
        """Every violation the batch would cause, net of permitted deviations (empty = passes)."""
        return self.assess(orders)[0]

    def passes(self, orders: Iterable[Order]) -> bool:
        """True iff the batch causes no (unpermitted) violation."""
        if self._may_deviate:
            return not self.assess(orders)[0]
        after = self.project(orders)  # fast path: stop at the first failing rule
        return not any(r.check(self.before, after, self.client, self.ctx) for r in self.rules)

    def deviations(self, orders: Sequence[Order], permitted: Sequence[Violation]
                   ) -> list[PermittedDeviation]:
        """Records of the permitted B3 deviations of an approved batch."""
        if not permitted:
            return []
        assert self._b3 is not None
        after = self.project(orders)
        mb = self._b3.measures(self.before, self.client, self.ctx)
        ma = self._b3.measures(after, self.client, self.ctx)
        out: list[PermittedDeviation] = []
        for v in sorted(permitted, key=lambda x: (x.rule_id, x.key)):
            by = self._overridden_by(v, after)
            assert by is not None
            if by == "B4":
                assert self._b4 is not None
                b4_after = self._b4.measures(after, self.client, self.ctx).get("portfolio", ZERO)
                why = (f"risk ceiling (B4) overrides class minimum, B4 excess "
                       f"{self._b4_before:.6f} -> {b4_after:.6f}")
            else:
                why = f"{by} cure (sale of a banned holding) overrides class minimum"
            out.append(PermittedDeviation(
                client_id=self.client.client_id, rule_id=v.rule_id, key=v.key,
                day=self.market.day, overridden_by=by, measure_before=mb.get(v.key, ZERO),
                measure_after=ma.get(v.key, ZERO), reason=f"{v.reason}; permitted: {why}",
            ))
        return out


def is_class_min(v: Violation) -> bool:
    """True for a B3 class-minimum violation (the only kind the precedence policy may permit)."""
    return v.rule_id == "B3" and v.key.endswith(":min")


def max_passing_quantity(evaluator: BatchEvaluator, prefix: Sequence[Order], order: Order) -> int:
    """Largest q in [0, order.quantity] such that ``prefix + [order at q]`` passes.

    Assumes ``prefix`` passes (q = 0) and that passing is a threshold in q (see module doc).
    """
    if evaluator.passes([*prefix, order]):
        return order.quantity
    lo, hi = 0, order.quantity  # lo passes, hi fails
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if evaluator.passes([*prefix, with_quantity(order, mid)]):
            lo = mid
        else:
            hi = mid
    return lo


def _gate_violation(rule_id: str, order: Order, reason: str) -> Violation:
    return Violation(
        rule_id=rule_id,
        kind=RuleKind.GATE,
        client_id=order.client_id,
        reason=reason,
        instrument_id=order.instrument_id,
        key=order.instrument_id,
        order_id=order.order_id,
    )


def _rejection_key(r: Rejection) -> tuple[str, str, str, int, str, int, str, bool, str]:
    """A total order over *every* Order field, so rejections are listed independently of input
    order even when a hostile batch repeats an order_id with otherwise-different orders."""
    o = r.order
    return (o.order_id, o.instrument_id, o.side.value, o.quantity, o.client_id, o.decision_day,
            o.source, o.forced, o.reason)


class ComplianceGate:
    """Deterministic gate that projects, checks, repairs and approves order batches."""

    def __init__(self, config: ComplianceConfig, rules: Sequence[Rule] | None = None) -> None:
        self._config = config
        self._rules: tuple[Rule, ...] = tuple(rules) if rules is not None else default_rules()
        self._registry: dict[str, ApprovedOrder] = {}
        self._approved_order_ids: set[str] = set()
        self._adv_used: dict[int, dict[str, int]] = defaultdict(dict)
        self._audit: list[GateDecision] = []
        self._seq = 0

    # --- public API -----------------------------------------------------------------------

    @property
    def rules(self) -> tuple[Rule, ...]:
        """Rules applied, in evaluation order."""
        return self._rules

    def review(
        self,
        orders: Sequence[Order],
        before: Portfolio,
        client: Client,
        market: MarketContext,
        account: AccountContext | None = None,
    ) -> GateDecision:
        """Review an agent proposal. Orders with ``forced=True`` are rejected (G6)."""
        return self._review(orders, before, client, market, account or AccountContext(), False)

    def review_forced(
        self,
        orders: Sequence[Order],
        before: Portfolio,
        client: Client,
        market: MarketContext,
        account: AccountContext | None = None,
    ) -> GateDecision:
        """Review the monitor's corrective batch (orchestrator only). B5 is waived; every other
        rule applies. Non-forced orders are rejected (G5)."""
        return self._review(orders, before, client, market, account or AccountContext(), True)

    def verify(self, approved: ApprovedOrder) -> bool:
        """True iff this exact ApprovedOrder was issued by this gate (forged/altered -> False)."""
        return self._registry.get(approved.approval_id) == approved

    def lookup(self, approval_id: str) -> ApprovedOrder | None:
        """The ApprovedOrder issued under ``approval_id``, if any."""
        return self._registry.get(approval_id)

    @property
    def issued_count(self) -> int:
        """Number of approvals issued so far."""
        return len(self._registry)

    @property
    def audit_log(self) -> tuple[GateDecision, ...]:
        """Every decision made, in order (append-only)."""
        return tuple(self._audit)

    def adv_used(self, day: int) -> dict[str, int]:
        """Firm-wide approved volume per instrument on ``day``."""
        return dict(self._adv_used.get(day, {}))

    # --- internals ------------------------------------------------------------------------

    def _structural_screen(
        self, orders: Sequence[Order], client: Client, market: MarketContext, forced: bool
    ) -> tuple[list[Order], list[Rejection]]:
        day, assets = market.day, market.state.assets
        id_counts = Counter(o.order_id for o in orders)
        sides: dict[str, set[Side]] = defaultdict(set)
        for o in orders:
            sides[o.instrument_id].add(o.side)
        ok: list[Order] = []
        rejected: list[Rejection] = []
        for o in orders:
            v: list[Violation] = []
            if o.client_id != client.client_id:
                v.append(_gate_violation("G1", o, f"order for {o.client_id}, not {client.client_id}"))
            if id_counts[o.order_id] > 1:
                v.append(_gate_violation("G2", o, f"duplicate order_id {o.order_id} in batch"))
            elif o.order_id in self._approved_order_ids:
                v.append(_gate_violation("G2", o, f"order_id {o.order_id} already approved"))
            if o.decision_day != day:
                v.append(_gate_violation(
                    "G3", o, f"decision_day {o.decision_day} != market day {day}"))
            if len(sides[o.instrument_id]) > 1:
                v.append(_gate_violation("G4", o, f"buy and sell of {o.instrument_id} in one batch"))
            if forced and not o.forced:
                v.append(_gate_violation("G5", o, "non-forced order in a forced review"))
            if not forced and o.forced:
                v.append(_gate_violation("G6", o, "forced flag not allowed from agents"))
            if o.instrument_id not in assets:
                v.append(Violation(
                    rule_id="H1", kind=RuleKind.HARD, client_id=o.client_id,
                    reason=f"unknown instrument {o.instrument_id}",
                    instrument_id=o.instrument_id, key=o.instrument_id, order_id=o.order_id,
                ))
            if v:
                rejected.append(Rejection(order=o, violations=tuple(v)))
            else:
                ok.append(o)
        return ok, rejected

    def _preclip(
        self, orders: list[Order], before: ProjectedState, market: MarketContext
    ) -> tuple[list[Order], list[Rejection], dict[str, list[Violation]]]:
        used_today = self._adv_used.get(market.day, {})
        held = dict(before.quantities)
        consumed: dict[str, int] = defaultdict(int)
        kept: list[Order] = []
        rejected: list[Rejection] = []
        notes: dict[str, list[Violation]] = defaultdict(list)
        for o in orders:
            iid, q = o.instrument_id, o.quantity
            if o.side is Side.SELL and q > held.get(iid, 0):
                avail = max(held.get(iid, 0), 0)
                notes[o.order_id].append(Violation(
                    rule_id="H3", kind=RuleKind.HARD, client_id=o.client_id, instrument_id=iid,
                    key=iid, order_id=o.order_id,
                    reason=f"sell of {q} {iid} exceeds holding {avail}; clipped",
                ))
                q = avail
            cap = H7Liquidity.cap(market.state.assets[iid].avg_daily_volume, self._config)
            remaining = max(cap - used_today.get(iid, 0) - consumed[iid], 0)
            if q > remaining:
                notes[o.order_id].append(Violation(
                    rule_id="H7", kind=RuleKind.HARD, client_id=o.client_id, instrument_id=iid,
                    key=iid, order_id=o.order_id,
                    reason=f"{q} {iid} exceeds remaining firm ADV allowance {remaining}; clipped",
                ))
                q = remaining
            if q <= 0:
                rejected.append(Rejection(order=o, violations=tuple(notes.pop(o.order_id))))
                continue
            if o.side is Side.SELL:
                held[iid] = held.get(iid, 0) - q
            consumed[iid] += q
            kept.append(o if q == o.quantity else with_quantity(o, q))
        return kept, rejected, notes

    def _review(
        self,
        orders: Sequence[Order],
        before_portfolio: Portfolio,
        client: Client,
        market: MarketContext,
        account: AccountContext,
        forced: bool,
    ) -> GateDecision:
        if before_portfolio.client_id != client.client_id:
            raise ValueError("portfolio and client do not match")
        day = market.day
        before = state_of(before_portfolio, market.state)
        originals = {o.order_id: o for o in orders}

        survivors, rejected = self._structural_screen(orders, client, market, forced)
        candidates, clip_rejects, notes = self._preclip(canonical_order(survivors), before, market)
        rejected.extend(clip_rejects)

        evaluator = BatchEvaluator(
            before, client, market, account, self._config, self._rules,
            self._adv_used.get(day, {}), forced,
        )
        if evaluator.passes(candidates):
            accepted = candidates
        else:
            accepted = []
            for o in candidates:
                if evaluator.passes([*accepted, o]):
                    accepted.append(o)
                    continue
                found = evaluator.violations([*accepted, o])
                q = max_passing_quantity(evaluator, accepted, o)
                if q >= 1:
                    notes[o.order_id].extend(found)
                    accepted.append(with_quantity(o, q))
                else:
                    reasons = (*notes.pop(o.order_id, []), *found)
                    rejected.append(Rejection(order=originals[o.order_id], violations=reasons))

        final, permitted = evaluator.assess(accepted)
        if final:  # pragma: no cover - would be a gate bug
            raise AssertionError(f"gate approved a violating batch: {final}")
        deviations = evaluator.deviations(accepted, permitted)

        approved: list[ApprovedOrder] = []
        repaired: list[Repair] = []
        used = self._adv_used[day]
        for o in accepted:
            self._seq += 1
            ao = ApprovedOrder(
                order=Order.model_validate(o.model_dump()),
                approval_id=f"APR-{day:04d}-{self._seq:06d}",
                approved_day=day,
            )
            self._registry[ao.approval_id] = ao
            self._approved_order_ids.add(o.order_id)
            used[o.instrument_id] = used.get(o.instrument_id, 0) + o.quantity
            approved.append(ao)
            original = originals[o.order_id]
            if o.quantity < original.quantity:
                repaired.append(Repair(
                    original=original, approved_quantity=o.quantity,
                    violations=tuple(notes.get(o.order_id, ())),
                ))

        decision = GateDecision(
            client_id=client.client_id,
            day=day,
            forced=forced,
            approved=tuple(approved),
            repaired=tuple(repaired),
            rejected=tuple(sorted(rejected, key=_rejection_key)),
            permitted_deviations=tuple(deviations),
        )
        self._audit.append(decision)
        return decision


def approved_quantities(decision: GateDecision) -> dict[str, int]:
    """Approved quantity per order_id (helper for reports and tests)."""
    return {a.order.order_id: a.order.quantity for a in decision.approved}
