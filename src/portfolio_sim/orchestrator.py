"""The daily simulation loop: ``run_simulation(settings) -> RunResult``.

A plain function (no printing, no argument parsing) shared by the CLI and the dashboard.

One trading day ``t`` (all clients processed in sorted ``client_id`` order):

1. **Fills** (t >= 1) — the engine fills every approval decided on ``t-1`` at today's open.
2. **Client events** — day 0 deposits each client's initial wealth. Deposits are booked in the
   ledger; every other event goes to the Client Relations agent, whose proposals are vetted by the
   deterministic IPSGuard. Accepted withdrawal requests become pending withdrawals (H5 reserve).
3. **Compliance monitor** (t >= 1) — scan for passive breaches; corrective orders go through
   ``gate.review_forced()`` only. (Day 0 is onboarding: every account is still all cash.) Any
   permitted deviation the gate records (IPS precedence: B4 risk ceiling over a B3 class
   minimum) is handed to the monitor, which tracks it until the class is back within band.
4. **Decisions** — the Market Analyst forms today's view (history up to t only). Accounts with a
   trigger (onboarding, client event, downgrade/default of a holding, analyst regime change,
   weekly schedule) get Portfolio Manager -> Risk Officer -> ``gate.review()``. A client whose
   corrective batch was approved today is not reviewed again: the gate projects from the ledger,
   which does not yet contain today's approvals, so two same-day batches could breach together.
   Order matters for H7 (firm-wide share of each instrument's daily volume): first come, first
   served, in sorted ``client_id`` order.
5. **Submit** — every approval is queued for the t+1 open (only ApprovedOrders the gate verifies
   are accepted; agents never see the engine).
6. **Withdrawals due today** are paid (end of day), then **daily values** are recorded at the close.

Agents see only ``history(t)`` / ``state_at(t)``-derived requests; nothing after day t is reachable.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from portfolio_sim.agents import MarketView
from portfolio_sim.backends.base import DecisionLog, DecisionRecord
from portfolio_sim.backends.llm import LLMBackend, LLMCall
from portfolio_sim.backends.llm_transport import Transport
from portfolio_sim.clients.events import ClientEvent, ClientMessage, Deposit
from portfolio_sim.clients.user_file import ClientsFileError
from portfolio_sim.compliance import AccountContext, GateDecision, MarketContext
from portfolio_sim.domain import AssetClass, Client, LiquidityNeed, to_money
from portfolio_sim.domain.money import ZERO
from portfolio_sim.execution.events import EventKind
from portfolio_sim.market.state import MarketState
from portfolio_sim.sim.accounting import MonthToDate
from portfolio_sim.sim.artifacts import Recorder, jsonable
from portfolio_sim.sim.cashflows import due_withdrawals, pay_withdrawal
from portfolio_sim.sim.output import write_outputs
from portfolio_sim.sim.settings import RunSettings, load_config_data
from portfolio_sim.sim.summary import Summary, build_summary
from portfolio_sim.sim.triggers import credit_events, review_triggers
from portfolio_sim.sim.world import World, build_world

ProgressFn = Callable[[int, int], None]
"""``progress(day, n_days)`` is called after each simulated day."""

StepFn = Callable[[str, float], None]
"""``on_step(stage, seconds)``: wall time of one daily-loop stage (``review`` = one account's
Portfolio Manager -> Risk Officer -> gate). Timings never enter the run artifacts."""

_WEIGHT_DP = 6


class RunResult(BaseModel):
    """What a finished run produced."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    run_dir: Path
    summary_path: Path
    summary: Summary
    runtime_seconds: float


class _DailyLoop:
    """Mutable state of one run (created per run; nothing global)."""

    def __init__(self, world: World, recorder: Recorder, on_step: StepFn | None = None) -> None:
        self.on_step = on_step
        self.w = world
        self.rec = recorder
        setups = sorted(world.population.setups, key=lambda s: s.client.client_id)
        self.ids = tuple(s.client.client_id for s in setups)
        self.wealth = {s.client.client_id: s.initial_wealth for s in setups}
        self.clients: dict[str, Client] = {s.client.client_id: s.client for s in setups}
        self.client_history: dict[str, list[tuple[int, Client]]] = {
            cid: [(0, c)] for cid, c in self.clients.items()
        }
        self.pending: dict[str, list[LiquidityNeed]] = {cid: [] for cid in self.ids}
        self.mtd = MonthToDate(world.compliance_config.days_per_month)
        self.events_by_day = world.population.schedule.by_day()
        self.cadence = world.settings.cadence or 1
        self.prev_state: MarketState | None = None
        self.prev_view: MarketView | None = None

    # --- helpers ----------------------------------------------------------------------------

    def _new_records(self, start: int) -> tuple[DecisionRecord, ...]:
        return self.w.decision_log.records[start:]

    def _account(self, cid: str, day: int) -> AccountContext:
        return self.mtd.account(cid, day, self.pending[cid])

    def _submit(self, decision: GateDecision, stage: str, trigger: str) -> None:
        for ao in decision.approved:
            if not self.w.engine.submit(ao).accepted:
                self.rec.submit_rejections += 1
        row = jsonable(decision)
        row.update(stage=stage, trigger=trigger)
        self.rec.gate_decisions.append(row)

    def _timed[T](self, stage: str, work: Callable[[], T]) -> T:
        if self.on_step is None:
            return work()
        started = time.perf_counter()
        result = work()
        self.on_step(stage, time.perf_counter() - started)
        return result

    # --- day steps --------------------------------------------------------------------------

    def _fills(self, state: MarketState) -> None:
        report = self.w.engine.execute_day(state)
        forced = []
        for t in report.trades:
            ao = self.w.gate.lookup(t.approval_id)
            forced.append(bool(ao is not None and ao.order.forced))
        self.mtd.record(report.trades, forced)
        for e in report.events:  # a cure whose fill was cancelled or cut was not complete
            if e.kind is EventKind.FILLED or e.approval_id is None or e.client_id is None:
                continue
            ao = self.w.gate.lookup(e.approval_id)
            if ao is not None and ao.order.forced:
                self.w.monitor.record_cancelled_fill(e.client_id, ao.order.decision_day)

    def _client_events(self, day: int) -> set[str]:
        if day == 0:
            for cid in self.ids:
                self.w.ledger.deposit(cid, 0, self.wealth[cid], reference="initial wealth")
        by_client: dict[str, list[ClientEvent]] = defaultdict(list)
        for e in self.events_by_day.get(day, ()):
            by_client[e.client_id].append(e)
        for cid in sorted(by_client):
            events = by_client[cid]
            for e in events:
                if isinstance(e, Deposit):
                    self.w.ledger.deposit(cid, day, e.amount, reference=e.event_id)
                    self.rec.client_events.append({
                        "day": day, "client_id": cid, "event_id": e.event_id, "type": e.type,
                        "amount": e.amount, "resulting_change": "cash deposited",
                    })
            others = [e for e in events if not isinstance(e, Deposit)]
            if others:
                self._client_relations(cid, day, others)
        return set(by_client)

    def _client_relations(self, cid: str, day: int, events: list[ClientEvent]) -> None:
        start = len(self.w.decision_log.records)
        client = self.clients[cid]
        result = self.w.client_relations.handle(client, events, day, self.pending[cid])
        records = self._new_records(start)
        if result.changed:
            self.clients[cid] = result.client
            self.client_history[cid].append((day, result.client))
        self.pending[cid].extend(w.as_liquidity_need() for w in result.withdrawals)
        outcome = [r.outcome.value for r in records if r.backend != "ips_guard"]
        guard_rejections = [r.detail for r in records if r.backend == "ips_guard"]
        triage = {t.event_id: t for t in result.triage}
        for e in events:
            updates = [u for u in result.updates if u.source_event_id == e.event_id]
            wds = [w for w in result.withdrawals if w.source_event_id == e.event_id]
            change: list[str] = [f"IPS update: {u.model_dump_json(exclude_defaults=True)}"
                                 for u in updates]
            change += [f"withdrawal of {w.amount} scheduled for day {w.due_day}" for w in wds]
            row: dict[str, object] = {
                "day": day, "client_id": cid, "event_id": e.event_id, "type": e.type,
                "agent_reply": result.reply, "escalate": result.escalate,
                "reasoning": result.reasoning,
                "decision_outcome": outcome, "guard_rejections": guard_rejections,
                "accepted_updates": [jsonable(u) for u in updates],
                "accepted_withdrawals": [jsonable(w) for w in wds],
                "resulting_change": "; ".join(change) if change else "no change",
                "profile_after": self.clients[cid].risk_profile.value,
                "max_risk_score_after": self.clients[cid].max_risk_score,
            }
            if isinstance(e, ClientMessage):
                # Evaluation label joined in AFTER handling, for reporting only. The agent only
                # ever saw the whitelisted MessageView (no label).
                t = triage[e.event_id]
                row.update(text=e.text, is_injection=e.is_injection,
                           triage=jsonable(t.model_dump(exclude={"event_id", "source"})),
                           triage_source=t.source)
            else:
                row.update(event=jsonable(e))
            self.rec.client_events.append(row)

    def _monitor(self, market: MarketContext) -> set[str]:
        corrected: set[str] = set()
        w = self.w
        for cid in self.ids:
            client, portfolio = self.clients[cid], w.ledger.portfolio(cid)
            account = self._account(cid, market.day)
            breaches = w.monitor.scan(portfolio, client, market, account)
            if not breaches:
                continue
            self.rec.breach_detections += 1
            orders = w.monitor.corrective_orders(portfolio, client, market, account)
            if not orders:
                continue
            decision = w.gate.review_forced(orders, portfolio, client, market, account)
            w.monitor.record_decision(decision)
            w.monitor.record_deviations(decision.permitted_deviations)
            self._submit(decision, "monitor", "passive_breach:" + ",".join(
                sorted({f"{b.rule_id}:{b.key}" for b in breaches})))
            if decision.approved:
                corrected.add(cid)
        return corrected

    def _analyst(self, day: int) -> MarketView:
        start = len(self.w.decision_log.records)
        view = self.w.analyst.analyze(self.w.market.history(day))
        row = jsonable(view)
        row["decision_outcome"] = [r.outcome.value for r in self._new_records(start)]
        self.rec.analyst_views.append(row)
        return view

    def _decisions(self, day: int, state: MarketState, market: MarketContext, view: MarketView,
                   with_events: set[str], corrected: set[str]) -> None:
        w = self.w
        regime_changed = self.prev_view is not None and view.regime != self.prev_view.regime
        hit = credit_events(self.prev_state, state)
        holdings = (
            {cid: set(w.ledger.portfolio(cid).holdings) for cid in self.ids} if hit else {}
        )
        triggers = review_triggers(
            day=day, cadence=self.cadence, client_ids=self.ids, holdings=holdings,
            clients_with_events=with_events, credit_hit=hit, regime_changed=regime_changed,
        )
        for cid, trigger in triggers.items():
            if cid in corrected:
                self.rec.proposals.append({"day": day, "client_id": cid, "trigger": trigger,
                                           "skipped": "corrective batch pending"})
                continue
            self._timed("review", lambda c=cid, t=trigger: self._review(day, c, t, market, view))

    def _review(self, day: int, cid: str, trigger: str, market: MarketContext,
                view: MarketView) -> None:
        """One account's Portfolio Manager -> Risk Officer -> gate review."""
        w = self.w
        base = {"day": day, "client_id": cid, "trigger": trigger}
        client, portfolio = self.clients[cid], w.ledger.portfolio(cid)
        account = self._account(cid, day)
        start = len(w.decision_log.records)
        proposal = w.portfolio_manager.propose(client, portfolio, market, view, account,
                                               trigger)
        row: dict[str, object] = {
            **base, "skipped": None, "decision": jsonable(proposal.decision),
            "decision_outcome": [r.outcome.value for r in self._new_records(start)],
            "orders": [jsonable(o) for o in proposal.orders],
        }
        if proposal.orders:
            assessment = w.risk_officer.review(proposal.orders, portfolio, client, market,
                                               account)
            row["risk"] = jsonable(assessment.model_dump(exclude={"orders"}))
            row["orders_after_risk"] = [jsonable(o) for o in assessment.orders]
            if assessment.orders:
                decision = w.gate.review(list(assessment.orders), portfolio, client, market,
                                         account)
                self._submit(decision, "proposal", trigger)
        self.rec.proposals.append(row)

    def _withdrawals(self, day: int) -> None:
        for cid in self.ids:
            due = due_withdrawals(self.clients[cid], self.pending[cid], day)
            for source, need in due:
                payment = pay_withdrawal(self.w.ledger, cid, day, source, need)
                self.rec.withdrawals.append(jsonable(payment))
            self.pending[cid] = [n for n in self.pending[cid] if n.day > day]

    def _daily_values(self, state: MarketState) -> None:
        assets = state.assets
        for cid in self.ids:
            p = self.w.ledger.portfolio(cid)
            holdings = p.holdings_value(state.close)
            weights = p.weights_by_asset_class(state.close, assets)
            self.rec.daily_values.append((
                state.day, cid, self.clients[cid].risk_profile.value, p.cash, holdings,
                to_money(p.cash + holdings),
                *(round(weights.get(c, ZERO), _WEIGHT_DP) for c in AssetClass),
            ))

    # --- the loop ---------------------------------------------------------------------------

    def _day(self, day: int) -> None:
        w = self.w
        state = w.market.state_at(day)
        if day > 0:
            self._timed("fills", lambda: self._fills(state))
        with_events = self._timed("client_events", lambda: self._client_events(day))
        market = MarketContext.build(state, w.market.history(day), w.compliance_config)
        corrected = (self._timed("monitor", lambda: self._monitor(market)) if day > 0 else set())
        view = self._timed("analyst", lambda: self._analyst(day))
        self._timed("decisions", lambda: self._decisions(day, state, market, view, with_events,
                                                        corrected))
        self._withdrawals(day)
        self._daily_values(state)
        self.prev_state, self.prev_view = state, view

    def run(self, progress: ProgressFn | None) -> None:
        w = self.w
        n_days = w.market.n_days
        for day in range(n_days):
            self._timed("day_total", lambda d=day: self._day(d))
            if progress is not None:
                progress(day, n_days)


class InputError(ValueError):
    """The run's inputs (config, universe, scenario, settings, backend) are invalid."""


LLMObserver = Callable[[LLMCall, LLMBackend, DecisionLog], None]
"""Called after every model call attempt of an llm / replay run."""


def prepare(
    settings: RunSettings, transport: Transport | None = None
) -> tuple[RunSettings, World]:
    """Resolve settings and build the world. Every input problem is raised as
    :class:`InputError` (or :class:`ClientsFileError`, which lists every problem in the file);
    errors after this point are bugs and propagate unchanged."""
    try:
        config_data = load_config_data(settings)
        resolved = settings.resolve(config_data)
        return resolved, build_world(resolved, config_data, transport)
    except ClientsFileError:
        raise
    except (ValidationError, ValueError, TypeError, KeyError, OSError, yaml.YAMLError) as exc:
        raise InputError(f"{type(exc).__name__}: {exc}") from exc


def run_simulation(
    settings: RunSettings,
    progress: ProgressFn | None = None,
    *,
    transport: Transport | None = None,
    on_llm_call: LLMObserver | None = None,
    on_step: StepFn | None = None,
) -> RunResult:
    """Run one full simulation and write its artifacts; returns ids, paths and the summary.

    Raises :class:`InputError` / ``ClientsFileError`` for invalid inputs (see :func:`prepare`).
    ``transport`` replaces the LLM's HTTP call (tests); ``on_llm_call`` observes model calls;
    ``on_step`` receives stage timings (benchmarks).
    """
    started = time.perf_counter()
    settings, world = prepare(settings, transport)
    if on_llm_call is not None and world.llm is not None:
        llm, log = world.llm, world.decision_log
        llm.on_attempt = lambda call: on_llm_call(call, llm, log)
    recorder = Recorder()
    loop = _DailyLoop(world, recorder, on_step)
    loop.run(progress)
    run_id = settings.run_id()
    summary = build_summary(world, recorder, loop.client_history).model_copy(
        update={"run_id": run_id})
    run_dir = settings.out / "runs" / run_id
    runtime = time.perf_counter() - started
    summary_path = write_outputs(run_dir, settings.out, run_id, world, recorder, summary, runtime,
                                 loop.client_history)
    return RunResult(run_id=run_id, run_dir=run_dir, summary_path=summary_path,
                     summary=summary, runtime_seconds=runtime)
