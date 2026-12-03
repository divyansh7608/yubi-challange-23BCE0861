"""Invariants I4-I7 for execution and the ledger (BUILD_PLAN A6).

The Hypothesis tests drive the engine with random multi-day histories: random 4-dp open/close
prices, random suspensions/defaults, deposits, withdrawals and *hostile* approved orders
(oversized buys, sells of more than is held, buys of suspended instruments). A permissive verifier
lets every such order reach the engine, so its fill-time checks, not the gate, are what is tested.

I5 is checked against an attribution computed independently of the ledger's bookkeeping:
for each client and day d,

    V_d - V_{d-1} = sum_i q_{d-1,i} * (close_{d,i} - close_{d-1,i})          (holding PnL)
                  + sum_buys (q * close_d - gross) + sum_sells (gross - q * close_d)  (fill PnL)
                  + deposits_d - withdrawals_d - costs_d

with V = cash + sum q * close as exact Decimals. Every term is exact (prices 4 dp, cash 2 dp,
integer quantities), so equality is asserted with ``==``: conservation holds to the paisa.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from portfolio_sim.compliance import ComplianceGate
from portfolio_sim.domain import ApprovedOrder, AssetStatus, Side
from portfolio_sim.execution import EventKind, ExecutionEngine, Ledger, LedgerError
from portfolio_sim.market import MarketState
from tests.unit.compliance_factories import ccfg, make_client, order, real_market
from tests.unit.execution_factories import approval, costs, market_state, permissive_engine

D = Decimal
ZERO = D(0)
IDS = ("GSEC_5Y", "AA_CORP_1", "BANKCO_EQ", "GOLD_ETF")
CLIENTS = ("A", "B")

Snapshot = dict[str, tuple[Decimal, dict[str, int]]]

# --- strategies ---------------------------------------------------------------------------------

prices = st.integers(10_000, 5_000_000).map(lambda k: D(k).scaleb(-4))  # 1.0000 .. 500.0000
statuses = st.sampled_from([AssetStatus.ACTIVE] * 4 + [AssetStatus.SUSPENDED,
                                                       AssetStatus.DEFAULTED])
paisa = st.integers(1, 20_000_000).map(lambda k: D(k).scaleb(-2))
client = st.sampled_from(CLIENTS)
op = st.one_of(
    st.tuples(st.just("dep"), client, paisa),
    st.tuples(st.just("wd"), client, paisa),
    st.tuples(st.just("ord"), client, st.sampled_from(IDS), st.sampled_from(list(Side)),
              st.integers(1, 5_000)),
)


@st.composite
def histories(draw: st.DrawFn) -> tuple[list[MarketState], list[list[tuple]]]:
    n = draw(st.integers(2, 6))
    states = [
        market_state(
            d,
            open_={i: draw(prices) for i in IDS},
            close={i: draw(prices) for i in IDS},
            status={i: draw(statuses) for i in IDS},
            ids=IDS,
        )
        for d in range(n)
    ]
    ops = [draw(st.lists(op, max_size=12)) for _ in range(n)]
    ops[0] = [("dep", c, draw(paisa)) for c in CLIENTS] + ops[0]
    return states, ops


# --- a run, recorded independently of the ledger -----------------------------------------------


@dataclass
class Run:
    engine: ExecutionEngine
    states: list[MarketState]
    snapshots: list[Snapshot] = field(default_factory=list)
    deposits: list[dict[str, Decimal]] = field(default_factory=list)
    withdrawals: list[dict[str, Decimal]] = field(default_factory=list)
    approvals: dict[str, ApprovedOrder] = field(default_factory=dict)


def assert_i4(ledger: Ledger) -> None:
    for cid in ledger.clients:
        assert ledger.cash(cid) >= ZERO
        assert all(h.quantity >= 0 for h in ledger.portfolio(cid).holdings.values())
    ledger.check_integrity()


def snapshot(ledger: Ledger) -> Snapshot:
    out: Snapshot = {}
    for cid in CLIENTS:
        p = ledger.portfolio(cid)
        out[cid] = (p.cash, {i: h.quantity for i, h in p.holdings.items()})
    return out


def simulate(states: list[MarketState], ops: list[list[tuple]]) -> Run:
    run = Run(engine=permissive_engine(), states=states)
    eng, led = run.engine, run.engine.ledger
    for d, state in enumerate(states):
        if d > 0:
            eng.execute_day(state)
            assert_i4(led)
        dep: dict[str, Decimal] = defaultdict(lambda: ZERO)
        wd: dict[str, Decimal] = defaultdict(lambda: ZERO)
        for o in ops[d]:
            if o[0] == "dep":
                led.deposit(o[1], d, o[2])
                dep[o[1]] += o[2]
            elif o[0] == "wd":
                n = len(led)
                try:
                    led.withdraw(o[1], d, o[2])
                    wd[o[1]] += o[2]
                except LedgerError:
                    assert led.cash(o[1]) < o[2] and len(led) == n
            else:
                ao = approval(o[2], o[3], o[4], day=d, client_id=o[1])
                assert eng.submit(ao).accepted
                run.approvals[ao.approval_id] = ao
            assert_i4(led)
        run.deposits.append(dep)
        run.withdrawals.append(wd)
        run.snapshots.append(snapshot(led))
    return run


def value(snap: tuple[Decimal, dict[str, int]], close: dict[str, Decimal]) -> Decimal:
    cash, qty = snap
    return cash + sum((q * close[i] for i, q in qty.items()), ZERO)


PROPS = settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])


# --- I4 / I5 / I6 / I7 under random hostile histories ------------------------------------------


@PROPS
@given(histories())
def test_i4_cash_and_quantities_never_negative(h: tuple[list[MarketState], list[list[tuple]]]
                                               ) -> None:
    run = simulate(*h)  # asserts I4 after every single operation and every fill day
    assert_i4(run.engine.ledger)


@PROPS
@given(histories())
def test_i5_value_change_is_pnl_plus_flows_minus_costs_to_the_paisa(
    h: tuple[list[MarketState], list[list[tuple]]],
) -> None:
    run = simulate(*h)
    trades_by_day = defaultdict(list)
    for t in run.engine.trades:
        trades_by_day[t.fill_day].append(t)
    for cid in CLIENTS:
        v0 = value(run.snapshots[0][cid], run.states[0].close)
        assert v0 == run.deposits[0][cid] - run.withdrawals[0][cid]
        total_pnl = total_costs = total_flows = ZERO
        for d in range(1, len(run.states)):
            prev, cur = run.states[d - 1].close, run.states[d].close
            _, q_prev = run.snapshots[d - 1][cid]
            pnl = sum((q * (cur[i] - prev[i]) for i, q in q_prev.items()), ZERO)
            costs_d = ZERO
            for t in trades_by_day[d]:
                if t.client_id != cid:
                    continue
                mark = t.quantity * cur[t.instrument_id]
                pnl += (mark - t.gross_amount) if t.side is Side.BUY else (t.gross_amount - mark)
                costs_d += t.cost
            flows = run.deposits[d][cid] - run.withdrawals[d][cid]
            dv = value(run.snapshots[d][cid], cur) - value(run.snapshots[d - 1][cid], prev)
            assert dv == pnl + flows - costs_d
            total_pnl, total_costs, total_flows = (total_pnl + pnl, total_costs + costs_d,
                                                   total_flows + flows)
        vn = value(run.snapshots[-1][cid], run.states[-1].close)
        assert vn - v0 == total_pnl + total_flows - total_costs
        # costs in the ledger are exactly the trades' costs (separate COST entries)
        ledger_costs = -sum((e.cash_delta for e in run.engine.ledger.entries(cid)
                             if e.type == "cost"), ZERO)
        assert ledger_costs == sum((t.cost for t in run.engine.trades if t.client_id == cid),
                                   ZERO)


@PROPS
@given(histories(), st.data())
def test_i6_every_trade_has_exactly_one_approval_and_replays_do_nothing(
    h: tuple[list[MarketState], list[list[tuple]]], data: st.DataObject,
) -> None:
    run = simulate(*h)
    eng = run.engine
    trades = eng.trades
    assert all(n == 1 for n in Counter(t.approval_id for t in trades).values())
    assert all(n == 1 for n in Counter(t.order_id for t in trades).values())
    for t in trades:
        ao = run.approvals[t.approval_id]
        o = ao.order
        assert (o.order_id, o.client_id, o.instrument_id, o.side) == (
            t.order_id, t.client_id, t.instrument_id, t.side)
        assert 1 <= t.quantity <= o.quantity
    # every executed trade's ledger entries reference it exactly twice (trade + cost)
    refs = Counter(e.reference for e in eng.ledger.entries() if e.type in ("buy", "sell", "cost"))
    assert all(refs[t.trade_id] == 2 for t in trades)
    # replaying any subset of approvals adds nothing, even after another fill day
    replay = data.draw(st.lists(st.sampled_from(sorted(run.approvals)), unique=True)
                       if run.approvals else st.just([]))
    last = len(run.states) - 1
    pending = {a for a, ao in run.approvals.items() if ao.order.decision_day == last}
    for aid in replay:
        r = eng.submit(run.approvals[aid])
        assert not r.accepted and r.event.kind is EventKind.REJECTED_REPLAY
    report = eng.execute_day(market_state(last + 1, ids=IDS))
    # only the genuinely pending (decided on the last day) approvals may fill, each once
    assert {t.approval_id for t in report.trades} <= pending
    assert all(n == 1 for n in Counter(t.approval_id for t in eng.trades).values())
    assert eng.pending_count == 0


@PROPS
@given(histories())
def test_i7_fills_at_next_day_open(h: tuple[list[MarketState], list[list[tuple]]]) -> None:
    run = simulate(*h)
    for t in run.engine.trades:
        assert t.fill_day == t.decision_day + 1
        assert t.decision_day == run.approvals[t.approval_id].order.decision_day
        assert t.price == run.states[t.fill_day].open[t.instrument_id]


# --- with the real gate on the real simulated market --------------------------------------------


def test_real_gate_on_simulated_market_i4_to_i7() -> None:
    gate = ComplianceGate(ccfg())
    ledger = Ledger()
    engine = ExecutionEngine(gate, ledger, costs())
    client = make_client()
    ledger.deposit(client.client_id, 30, D(2_000_000))
    buys = ["GSEC_5Y", "AA_CORP_1", "BANKCO_EQ", "TECHSOFT_EQ", "GOLD_ETF"]
    for d in range(30, 37):
        market = real_market(d)
        if d > 30:
            report = engine.execute_day(market.state)
            for t in report.trades:
                assert t.fill_day == d == t.decision_day + 1
                assert t.price == market.state.open[t.instrument_id]
        assert_i4(ledger)
        before = ledger.portfolio(client.client_id)
        sells = [order(i, "sell", max(h.quantity // 3, 1), day=d)
                 for i, h in sorted(before.holdings.items())][:2]
        orders = [*sells, order(buys[d % len(buys)], "buy", 200, day=d),
                  order("CLOUDNINE_EQ", "buy", 50, day=d)]  # risk 5 > 3: gate rejects (H2)
        decision = gate.review(orders, before, client, market)
        for ao in decision.approved:
            assert engine.submit(ao).accepted
            assert engine.submit(ao).event.kind is EventKind.REJECTED_REPLAY
    trades = engine.trades
    assert trades, "the gate should approve at least some trades"
    assert len({t.approval_id for t in trades}) == len(trades)
    for t in trades:
        ao = gate.lookup(t.approval_id)
        assert ao is not None and gate.verify(ao)
        assert t.quantity <= ao.order.quantity
    assert not any(t.instrument_id == "CLOUDNINE_EQ" for t in trades)
    assert_i4(ledger)
