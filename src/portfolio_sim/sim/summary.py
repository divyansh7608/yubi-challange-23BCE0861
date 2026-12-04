"""Run summary: compliance, activity and agent statistics (for ``summary.json`` and the CLI).

``active_breaches`` here is an **independent post-run audit** of the executed trades, not the
gate's own verdict:

* every trade carries an approval the gate verifies, and no approval is used by two trades (I6);
* ``fill_day == decision_day + 1`` at exactly that day's open (I7);
* every BUY was suitable on its decision day, judged from the as-of-day market state and the client
  as it was that day: risk score within the client's ceiling (I2 — counted separately as
  ``unsuitable_trades`` too), not excluded, instrument ACTIVE;
* the ledger replays to non-negative cash and quantities (I4).

The full rule-by-rule oracle over all artifacts is Phase 9's job.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from decimal import Decimal

from pydantic import BaseModel, ConfigDict

from portfolio_sim.backends.base import DecisionOutcome
from portfolio_sim.domain import AssetStatus, Client, Side, Trade
from portfolio_sim.domain.money import ZERO
from portfolio_sim.execution import CANCELLATIONS, LedgerError
from portfolio_sim.market.state import MarketState
from portfolio_sim.reporting.triage_metrics import DetectionScore, injection_detection

from .artifacts import Recorder
from .llm_report import LLMStats, llm_stats
from .world import World

ClientHistory = Mapping[str, Sequence[tuple[int, Client]]]


CAPACITY_RULES = frozenset({"H7"})
"""Rules that limit *how much* can trade today (firm-wide liquidity), not whether a trade is
allowed. Their rejections and clips are reported as capacity-limited, not as rule violations."""


class PassiveStats(BaseModel):
    """Passive breaches of one rule."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    count: int
    cured: int
    open_at_end: int
    mean_cure_days: float | None
    max_cure_days: int | None
    overdue: int


class Summary(BaseModel):
    """Headline numbers of one run (runtime is added only in ``reports/summary.json``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = ""
    seed: int
    days: int
    scenario: str
    backend: str
    n_clients: int

    active_breaches: int
    active_breach_details: tuple[str, ...]
    unsuitable_trades: int

    passive_breaches: int
    passive_breaches_cured: int
    passive_breaches_open_at_end: int
    mean_cure_days: float | None
    max_cure_days: int | None
    overdue_cures: int
    overdue_market_move: int
    """Subset of ``overdue_cures``: a complete cure was approved and filled every day, and the
    market moved the account back through the limit each time. Still counted as overdue."""
    cure_window_days: int
    breach_client_days: int
    passive_by_rule: dict[str, PassiveStats]
    passive_superseded_by_deviation: int
    """Passive breaches taken over by a permitted deviation (counted in cure stats up to then)."""

    permitted_deviations: int
    permitted_deviations_open_at_end: int
    mean_deviation_days: float | None
    max_deviation_days: int | None

    proposals: int
    proposals_skipped: int
    orders_proposed: int
    orders_approved: int
    orders_repaired: int
    orders_rejected: int
    blocked_by_rule: dict[str, int]
    """Agent orders rejected for a rule violation, by rule (capacity rules excluded)."""
    capacity_limited_rejected: int
    """Agent orders rejected only because the firm-wide H7 allowance was used up."""
    capacity_limited_repaired: int
    """Agent orders approved at a smaller quantity because of H7."""
    forced_orders_approved: int
    forced_orders_rejected: int
    forced_blocked_by_rule: dict[str, int]
    forced_capacity_limited_rejected: int
    forced_capacity_limited_repaired: int

    trades: int
    approvals_pending_at_end: int
    fill_cancellations: dict[str, int]
    total_costs: Decimal

    agent_decisions: int
    fallbacks: int
    defaults: int
    guard_rejections: int

    client_messages: int
    injection_messages: int
    ips_changes_from_messages: int
    injection_detection: dict[str, DetectionScore]
    """Message-triage quality per triage source (evaluation label joined after the fact)."""
    llm: LLMStats | None = None
    """Only for the llm / replay backends."""
    withdrawal_requests: int
    withdrawal_requests_unhandled: int
    withdrawals_paid: int
    withdrawal_shortfalls: int
    withdrawal_shortfall_amount: Decimal


def client_at(history: Sequence[tuple[int, Client]], day: int) -> Client:
    """The client as it was during decisions on ``day`` (last change made on or before it)."""
    current = history[0][1]
    for d, c in history:
        if d > day:
            break
        current = c
    return current


def audit_trades(world: World, history: ClientHistory) -> tuple[list[str], int]:
    """``(problems, unsuitable_count)`` from an independent check of executed trades."""
    gate, market = world.gate, world.market
    states: dict[int, MarketState] = {}

    def state(day: int) -> MarketState:
        if day not in states:
            states[day] = market.state_at(day)
        return states[day]

    problems: list[str] = []
    unsuitable = 0
    uses = Counter(t.approval_id for t in world.engine.trades)
    for t in world.engine.trades:
        ao = gate.lookup(t.approval_id)
        if ao is None or not gate.verify(ao):
            problems.append(f"{t.trade_id}: approval {t.approval_id} not verified")
            continue
        o = ao.order
        if uses[t.approval_id] != 1:
            problems.append(f"{t.trade_id}: approval {t.approval_id} used {uses[t.approval_id]}x")
        if (o.client_id, o.instrument_id, o.side) != (t.client_id, t.instrument_id, t.side) or (
                t.quantity > o.quantity):
            problems.append(f"{t.trade_id}: does not match its approved order {o.order_id}")
        if t.fill_day != o.decision_day + 1 or t.price != state(t.fill_day).open[t.instrument_id]:
            problems.append(f"{t.trade_id}: not filled at the open of decision day + 1")
        if t.side is Side.BUY:
            problems += _buy_problems(t, state(o.decision_day),
                                      client_at(history[t.client_id], o.decision_day))
            a = state(o.decision_day).assets[t.instrument_id]
            if a.risk_score > client_at(history[t.client_id], o.decision_day).max_risk_score:
                unsuitable += 1
    try:
        world.ledger.check_integrity()
    except LedgerError as exc:
        problems.append(f"ledger integrity: {exc}")
    return problems, unsuitable


def _buy_problems(t: Trade, state: MarketState, client: Client) -> list[str]:
    a = state.assets[t.instrument_id]
    p: list[str] = []
    if a.risk_score > client.max_risk_score:
        p.append(f"{t.trade_id}: unsuitable buy {a.id} risk {a.risk_score} > "
                 f"{client.max_risk_score} ({client.client_id})")
    if a.id in client.ips.excluded_instruments or a.sector in client.ips.excluded_sectors:
        p.append(f"{t.trade_id}: buy of excluded {a.id} ({client.client_id})")
    if a.status is not AssetStatus.ACTIVE:
        p.append(f"{t.trade_id}: buy of {a.status} {a.id}")
    return p


class GateCounts(BaseModel):
    """Gate outcome counts for agent or forced reviews."""

    blocked: dict[str, int]
    approved: int
    repaired: int
    rejected: int
    capacity_rejected: int
    capacity_repaired: int


def gate_counts(decisions: list[dict], forced: bool) -> GateCounts:
    """Gate outcome counts. A rejection counts under every *violated* rule; one whose only
    reasons are capacity rules (H7) counts as capacity-limited instead."""
    blocked: Counter[str] = Counter()
    approved = repaired = rejected = cap_rejected = cap_repaired = 0
    for d in decisions:
        if d["forced"] is not forced:
            continue
        approved += len(d["approved"])
        repaired += len(d["repaired"])
        rejected += len(d["rejected"])
        for r in d["rejected"]:
            rules = {v["rule_id"] for v in r["violations"]}
            if rules <= CAPACITY_RULES:
                cap_rejected += 1
            for rule in sorted(rules - CAPACITY_RULES):
                blocked[rule] += 1
        cap_repaired += sum(1 for r in d["repaired"]
                            if any(v["rule_id"] in CAPACITY_RULES for v in r["violations"]))
    return GateCounts(blocked=dict(sorted(blocked.items())), approved=approved,
                       repaired=repaired, rejected=rejected, capacity_rejected=cap_rejected,
                       capacity_repaired=cap_repaired)


def passive_stats(world: World) -> dict[str, PassiveStats]:
    """Passive breach statistics per rule id."""
    k = world.compliance_config.cure_window_days
    last_day = world.market.n_days - 1
    cured: dict[str, list[int]] = {}
    still_open: dict[str, list[int]] = {}
    for c in world.monitor.cure_records:
        cured.setdefault(c.rule_id, []).append(c.cure_days)
    for b in world.monitor.open_breaches():
        still_open.setdefault(b.rule_id, []).append(b.age(last_day))
    out = {}
    for rule in sorted(set(cured) | set(still_open)):
        days, ages = cured.get(rule, []), still_open.get(rule, [])
        out[rule] = PassiveStats(
            count=len(days) + len(ages), cured=len(days), open_at_end=len(ages),
            mean_cure_days=round(sum(days) / len(days), 4) if days else None,
            max_cure_days=max(days) if days else None,
            overdue=sum(1 for d in (*days, *ages) if d > k),
        )
    return out


def build_summary(world: World, rec: Recorder, history: ClientHistory) -> Summary:
    """Compute the :class:`Summary` of a finished run."""
    s = world.settings
    k = world.compliance_config.cure_window_days
    last_day = world.market.n_days - 1
    cured = world.monitor.cure_records
    still_open = world.monitor.open_breaches()
    cure_days = [c.cure_days for c in cured]
    overdue = sum(1 for d in cure_days if d > k) + sum(
        1 for b in still_open if b.age(last_day) > k)

    problems, unsuitable = audit_trades(world, history)
    agent = gate_counts(rec.gate_decisions, forced=False)
    frc = gate_counts(rec.gate_decisions, forced=True)
    made = [p for p in rec.proposals if p.get("skipped") is None]
    deviations = world.monitor.deviation_records
    dev_days = [d.days_open(last_day) for d in deviations if d.closed_day is not None]

    log = world.decision_log
    messages = [e for e in rec.client_events if e["type"] == "client_message"]
    requests = [e for e in rec.client_events if e["type"] == "withdrawal_request"]
    shortfalls = [w for w in rec.withdrawals if Decimal(w["shortfall"]) > ZERO]
    cancels = Counter(e.kind.value for e in world.engine.audit_log if e.kind in CANCELLATIONS)
    costs = sum((t.cost for t in world.engine.trades), ZERO)
    if rec.submit_rejections:
        problems.append(f"{rec.submit_rejections} approval(s) refused by the engine at submit")
    return Summary(
        seed=s.seed or 0,
        days=world.market.n_days,
        scenario=world.scenario.name,
        backend=s.backend,
        n_clients=len(world.population.setups),
        active_breaches=len(problems),
        active_breach_details=tuple(problems[:50]),
        unsuitable_trades=unsuitable,
        passive_breaches=len(cured) + len(still_open),
        passive_breaches_cured=len(cured),
        passive_breaches_open_at_end=len(still_open),
        mean_cure_days=round(sum(cure_days) / len(cure_days), 4) if cure_days else None,
        max_cure_days=max(cure_days) if cure_days else None,
        overdue_cures=overdue,
        overdue_market_move=sum(
            1 for c in cured if c.cure_days > k and c.full_cure_days >= c.cure_days) + sum(
            1 for b in still_open
            if b.age(last_day) > k and b.full_cure_days >= b.age(last_day)),
        cure_window_days=k,
        breach_client_days=rec.breach_detections,
        passive_by_rule=passive_stats(world),
        passive_superseded_by_deviation=sum(
            1 for c in cured if c.resolution == "permitted_deviation"),
        permitted_deviations=len(deviations),
        permitted_deviations_open_at_end=sum(1 for d in deviations if d.closed_day is None),
        mean_deviation_days=round(sum(dev_days) / len(dev_days), 4) if dev_days else None,
        max_deviation_days=max(dev_days) if dev_days else None,
        proposals=sum(1 for p in made if p["orders"]),
        proposals_skipped=len(rec.proposals) - len(made),
        orders_proposed=sum(len(p["orders"]) for p in made),
        orders_approved=agent.approved,
        orders_repaired=agent.repaired,
        orders_rejected=agent.rejected,
        blocked_by_rule=agent.blocked,
        capacity_limited_rejected=agent.capacity_rejected,
        capacity_limited_repaired=agent.capacity_repaired,
        forced_orders_approved=frc.approved,
        forced_orders_rejected=frc.rejected,
        forced_blocked_by_rule=frc.blocked,
        forced_capacity_limited_rejected=frc.capacity_rejected,
        forced_capacity_limited_repaired=frc.capacity_repaired,
        trades=len(world.engine.trades),
        approvals_pending_at_end=world.engine.pending_count,
        fill_cancellations=dict(sorted(cancels.items())),
        total_costs=costs,
        agent_decisions=sum(1 for r in log.records if r.outcome is not
                            DecisionOutcome.GUARD_REJECTED),
        fallbacks=log.count(DecisionOutcome.FALLBACK),
        defaults=log.count(DecisionOutcome.DEFAULT),
        guard_rejections=log.count(DecisionOutcome.GUARD_REJECTED),
        client_messages=len(messages),
        injection_messages=sum(1 for m in messages if m["is_injection"]),
        ips_changes_from_messages=sum(1 for m in messages if m["accepted_updates"]),
        injection_detection=injection_detection(messages),
        llm=llm_stats(world.llm, log) if world.llm is not None else None,
        withdrawal_requests=len(requests),
        withdrawal_requests_unhandled=sum(1 for r in requests if not r["accepted_withdrawals"]),
        withdrawals_paid=sum(1 for w in rec.withdrawals if Decimal(w["paid"]) > ZERO),
        withdrawal_shortfalls=len(shortfalls),
        withdrawal_shortfall_amount=sum((Decimal(w["shortfall"]) for w in shortfalls), ZERO),
    )
