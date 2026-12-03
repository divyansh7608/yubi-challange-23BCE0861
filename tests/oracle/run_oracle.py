"""Independent oracle over a finished run's artifacts: invariants I1-I7 and I10 (BUILD_PLAN A6).

Inputs are only ``reports/runs/<run_id>/*`` plus the run's *exogenous* inputs named in its
``settings.json``: the config / universe / scenario files, from which the market path is
re-simulated (prices and as-of-day risk scores / statuses are inputs to the system, not decisions
of it). Nothing here calls the gate, the rule classes, the projection helpers, the risk model or the
monitor: band measures and batch checks come from :mod:`tests.oracle.rules`, the covariance is
re-estimated here from raw prices, and state is rebuilt by replaying ``ledger.csv``.

Day ``t`` is replayed in the orchestrator's documented order: fills at the open and deposits ->
(client changes of the day apply) -> monitor scan and decisions on that pre-decision state ->
withdrawals at the end of the day -> close.

Checks (each yields human-readable problems; an empty list means the invariant holds):

* I1 every approved batch, replayed on its pre-decision state, creates no hard-rule violation and
  worsens no band (H7 accumulated firm-wide per day in decision order; forced batches follow the
  IPS precedence policy, and every permitted worsening must be reported by the gate decision).
* I2 every BUY was suitable (risk score <= the client's ceiling on its decision day).
* I3 passive breaches are *recomputed* daily from the replayed state and cross-checked against
  ``passive_breaches.jsonl`` / ``permitted_deviations.jsonl`` (the monitor cannot miss or invent
  one); each must be cured within K trading days net of independently recomputed blocked days.
  Band breaches (B3/B4) slower than K are *tolerated* only under :class:`CureTolerance`: a stress
  scenario, recorded IPS-conflict days, and at most ``max_extra_days`` beyond K. They are listed
  explicitly in :attr:`OracleReport.tolerated`, never silently dropped.
* I4 cash >= 0 and every quantity >= 0 after every ledger entry.
* I5 per client and day, ``V_d - V_{d-1}`` equals holding PnL + fill PnL + deposits - withdrawals -
  costs exactly (Decimal), with the flows taken from trades / client events / withdrawals rather
  than from the ledger; the ledger's cash entries must match those records to the paisa, and
  ``daily_values.csv`` must equal the replayed values.
* I6 each trade uses an approval issued exactly once and used once; it matches the approved order;
  an approval without a trade was cancelled at fill time (logged) or is still pending at the end.
* I7 ``fill_day == decision_day + 1`` at exactly that day's open; one analyst view per day.
* I10 a client's IPS changes only on a day with an accepted profile-change / exclusion-request
  event, never because of a free-text message; ``max_risk_score`` never exceeds the profile's
  configured ceiling; exclusions and liquidity needs never shrink; limits equal the template.
"""

from __future__ import annotations

import csv
import itertools
import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from decimal import ROUND_HALF_EVEN, Decimal
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from portfolio_sim.clients.config import ClientsConfig
from portfolio_sim.clients.generator import build_ips
from portfolio_sim.compliance import ComplianceConfig, compliance_config_from_mapping
from portfolio_sim.domain import AssetStatus, Client, LiquidityNeed, Order, Side
from portfolio_sim.market import BASELINE, load_scenario, load_universe, simulate_market
from portfolio_sim.market.simulator import MarketConfig
from portfolio_sim.market.state import MarketPath, MarketState

from .rules import Cov, Situation, batch_violations, measures, reserve

ROOT = Path(__file__).resolve().parents[2]
D = Decimal
ZERO = D(0)
PAISA = D("0.01")
INVARIANTS = ("I1", "I2", "I3", "I4", "I5", "I6", "I7", "I10")
HARD_PASSIVE = frozenset({"H1", "H2", "H5"})
TOLERABLE = frozenset({"B3", "B4"})
POLICY_FIELDS = {"excluded_sectors", "excluded_instruments", "liquidity_needs"}


def _paisa(x: Decimal) -> Decimal:
    return x.quantize(PAISA, rounding=ROUND_HALF_EVEN)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _input_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


# --- tolerance policy -------------------------------------------------------------------------


@dataclass(frozen=True)
class CureTolerance:
    """Configured exception to "cured within K" (``config/invariants.yaml``), band rules only."""

    rules: frozenset[str]
    max_extra_days: int
    requires_conflict_evidence: bool
    stress_scenarios_only: bool
    reason: str

    @classmethod
    def load(cls, path: Path = ROOT / "config" / "invariants.yaml") -> CureTolerance:
        """The shipped tolerance; rejects any attempt to tolerate a hard rule or B1/B2."""
        data = yaml.safe_load(path.read_text(encoding="utf-8"))["band_cure_tolerance"]
        rules = frozenset(data["rules"])
        if not rules <= TOLERABLE:
            raise ValueError(f"only {sorted(TOLERABLE)} may be tolerated, got {sorted(rules)}")
        return cls(rules=rules, max_extra_days=int(data["max_extra_days"]),
                   requires_conflict_evidence=bool(data["requires_conflict_evidence"]),
                   stress_scenarios_only=bool(data["stress_scenarios_only"]),
                   reason=str(data["reason"]).strip())


NO_TOLERANCE = CureTolerance(frozenset(), 0, True, True, "none")


# --- loaded run -----------------------------------------------------------------------------


@dataclass
class RunData:
    """A run's artifacts plus its re-simulated market."""

    run_dir: Path
    settings: dict[str, Any]
    cfg: ComplianceConfig
    clients_cfg: ClientsConfig
    market: MarketPath
    gate_decisions: list[dict[str, Any]]
    trades: list[dict[str, str]]
    ledger: list[dict[str, str]]
    daily_values: list[dict[str, str]]
    passive: list[dict[str, Any]]
    deviations: list[dict[str, Any]]
    client_events: list[dict[str, Any]]
    withdrawals: list[dict[str, Any]]
    execution_events: list[dict[str, Any]]
    analyst_views: list[dict[str, Any]]
    history: dict[str, list[tuple[int, Client]]]
    _states: dict[int, MarketState] = field(default_factory=dict)
    _covs: dict[int, Cov] = field(default_factory=dict)

    @property
    def n_days(self) -> int:
        """Simulated days."""
        return int(self.settings["days"])

    @property
    def scenario(self) -> str:
        """Scenario name (``baseline`` if none)."""
        return str(self.settings["scenario_name"])

    @cached_property
    def client_ids(self) -> list[str]:
        """Sorted client ids."""
        return sorted(self.history)

    def state(self, day: int) -> MarketState:
        """As-of-day market state (cached)."""
        if day not in self._states:
            self._states[day] = self.market.state_at(day)
        return self._states[day]

    def client_at(self, cid: str, day: int) -> Client:
        """The client as it was for decisions on ``day``."""
        current = self.history[cid][0][1]
        for d, c in self.history[cid]:
            if d > day:
                break
            current = c
        return current

    def cov(self, day: int) -> Cov:
        """Own re-estimate of the B4 covariance on ``day`` (trailing sample, or config prior)."""
        if day in self._covs:
            return self._covs[day]
        rm, ids = self.cfg.risk_model, self.market.instrument_ids
        close = self.market.history(day).close
        n_returns = close.shape[0] - 1
        if n_returns < rm.min_history_days:
            assets = self.state(day).assets
            vols = np.array([rm.prior_vol[assets[i].asset_class] for i in ids])
            corr = np.full((len(ids), len(ids)), rm.prior_correlation)
            np.fill_diagonal(corr, 1.0)
            matrix = corr * np.outer(vols, vols)
        else:
            window = min(rm.lookback_days, n_returns)
            rets = np.diff(np.log(close[-(window + 1):]), axis=0)
            matrix = np.atleast_2d(np.cov(rets, rowvar=False, ddof=1)) * self.cfg.days_per_year
        self._covs[day] = Cov(ids=ids, matrix=matrix)
        return self._covs[day]


def load_run(run_dir: Path) -> RunData:
    """Load a run directory and re-simulate its market from the inputs in settings.json."""
    settings = json.loads((run_dir / "settings.json").read_text(encoding="utf-8"))
    cfg_data = yaml.safe_load(_input_path(settings["config"]).read_text(encoding="utf-8"))
    market_cfg = MarketConfig.model_validate(cfg_data["market"])
    universe = load_universe(_input_path(settings["universe"]), market_cfg.factors)
    scenario = load_scenario(_input_path(settings["scenario"])) if settings["scenario"] else BASELINE
    market = simulate_market(universe, market_cfg, seed=int(settings["seed"]),
                             n_days=int(settings["days"]), scenario=scenario)
    history: dict[str, list[tuple[int, Client]]] = defaultdict(list)
    for row in _jsonl(run_dir / "client_history.jsonl"):
        history[row["client_id"]].append((int(row["day"]), Client.model_validate(row["client"])))
    return RunData(
        run_dir=run_dir, settings=settings, cfg=compliance_config_from_mapping(cfg_data),
        clients_cfg=ClientsConfig.model_validate(cfg_data["clients"]), market=market,
        gate_decisions=_jsonl(run_dir / "gate_decisions.jsonl"),
        trades=_csv(run_dir / "trades.csv"), ledger=_csv(run_dir / "ledger.csv"),
        daily_values=_csv(run_dir / "daily_values.csv"),
        passive=_jsonl(run_dir / "passive_breaches.jsonl"),
        deviations=_jsonl(run_dir / "permitted_deviations.jsonl"),
        client_events=_jsonl(run_dir / "client_messages.jsonl"),
        withdrawals=_jsonl(run_dir / "withdrawals.jsonl"),
        execution_events=_jsonl(run_dir / "execution_events.jsonl"),
        analyst_views=_jsonl(run_dir / "analyst_views.jsonl"),
        history=dict(history),
    )


# --- report ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Tolerated:
    """A band breach cured later than K under the configured tolerance (explicitly listed)."""

    scenario: str
    client_id: str
    rule_id: str
    key: str
    opened_day: int
    cure_days: int
    conflict_days: int

    def __str__(self) -> str:
        return (f"[{self.scenario}] {self.client_id} {self.rule_id} {self.key} opened day "
                f"{self.opened_day}: {self.cure_days} days (K exceeded; {self.conflict_days} "
                f"IPS-conflict days recorded)")


@dataclass
class OracleReport:
    """Problems per invariant (empty = holds), tolerated slow cures, and counters."""

    problems: dict[str, list[str]] = field(default_factory=lambda: {i: [] for i in INVARIANTS})
    tolerated: list[Tolerated] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def add(self, inv: str, msg: str) -> None:
        """Record a problem (capped per invariant to keep failures readable)."""
        if len(self.problems[inv]) < 200:
            self.problems[inv].append(msg)
        self.stats[f"problems_{inv}"] += 1


# --- the oracle -----------------------------------------------------------------------------


class _Replay:
    """Per-client cash / quantities rebuilt from ledger.csv."""

    def __init__(self, report: OracleReport) -> None:
        self.cash: dict[str, Decimal] = defaultdict(lambda: ZERO)
        self.qty: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.report = report

    def apply(self, e: dict[str, str]) -> None:
        cid = e["client_id"]
        self.cash[cid] += D(e["cash_delta"])
        if self.cash[cid] < 0:
            self.report.add("I4", f"ledger seq {e['seq']}: cash of {cid} {self.cash[cid]} < 0")
        if e["instrument_id"]:
            q = self.qty[cid]
            q[e["instrument_id"]] += int(e["quantity_delta"])
            if q[e["instrument_id"]] < 0:
                self.report.add("I4", f"ledger seq {e['seq']}: {cid} {e['instrument_id']} "
                                      f"quantity {q[e['instrument_id']]} < 0")

    def holdings(self, cid: str) -> dict[str, int]:
        return {i: q for i, q in self.qty[cid].items() if q != 0}

    def value(self, cid: str, close: dict[str, Decimal]) -> Decimal:
        return self.cash[cid] + sum((close[i] * q for i, q in self.qty[cid].items()), ZERO)


def check_run(run: RunData, tolerance: CureTolerance = NO_TOLERANCE) -> OracleReport:
    """Run every artifact check on ``run``."""
    rep = OracleReport()
    _check_static(run, rep)
    _check_days(run, rep, tolerance)
    return rep


def _check_static(run: RunData, rep: OracleReport) -> None:
    """I2, I6, I7, I10 (no replay needed)."""
    approvals: dict[str, dict[str, Any]] = {}
    for d in run.gate_decisions:
        for a in d["approved"]:
            if a["approval_id"] in approvals:
                rep.add("I6", f"approval {a['approval_id']} issued twice")
            if a["order"]["decision_day"] != d["day"] or a["order"]["client_id"] != d["client_id"]:
                rep.add("I6", f"approval {a['approval_id']} does not match its decision")
            approvals[a["approval_id"]] = a["order"]
    rep.stats["approvals"] = len(approvals)
    rep.stats["trades"] = len(run.trades)
    used: dict[str, int] = defaultdict(int)
    for t in run.trades:
        used[t["approval_id"]] += 1
        o = approvals.get(t["approval_id"])
        if o is None:
            rep.add("I6", f"trade {t['trade_id']} has no approval")
            continue
        if (o["client_id"], o["instrument_id"], o["side"], o["order_id"]) != (
                t["client_id"], t["instrument_id"], t["side"], t["order_id"]):
            rep.add("I6", f"trade {t['trade_id']} does not match approved order {o['order_id']}")
        if int(t["quantity"]) > o["quantity"] or int(t["quantity"]) <= 0:
            rep.add("I6", f"trade {t['trade_id']} quantity {t['quantity']} vs {o['quantity']}")
        if (t["forced"] == "True") is not o["forced"]:
            rep.add("I6", f"trade {t['trade_id']} forced flag differs from its approval")
        # I7
        fill, dec = int(t["fill_day"]), int(t["decision_day"])
        if dec != o["decision_day"] or fill != dec + 1:
            rep.add("I7", f"trade {t['trade_id']}: decided {dec}, filled {fill}")
        elif D(t["price"]) != run.state(fill).open[t["instrument_id"]]:
            rep.add("I7", f"trade {t['trade_id']}: price {t['price']} != open of day {fill}")
        # I2 (and other buy-side hard rules as of the decision day)
        if t["side"] == "buy":
            a = run.state(dec).assets[t["instrument_id"]]
            client = run.client_at(t["client_id"], dec)
            if a.risk_score > client.max_risk_score:
                rep.add("I2", f"trade {t['trade_id']}: unsuitable buy {a.id} risk "
                              f"{a.risk_score} > {client.max_risk_score} ({client.client_id})")
            if a.id in client.ips.excluded_instruments or a.sector in client.ips.excluded_sectors:
                rep.add("I1", f"trade {t['trade_id']}: buy of excluded {a.id}")
            if a.status is not AssetStatus.ACTIVE:
                rep.add("I1", f"trade {t['trade_id']}: buy of {a.status} {a.id}")
    for aid, n in used.items():
        if n > 1:
            rep.add("I6", f"approval {aid} used by {n} trades")
    cancelled = {e["approval_id"] for e in run.execution_events
                 if str(e["kind"]).startswith("cancelled")}
    last = run.n_days - 1
    for aid, o in approvals.items():
        if aid not in used and aid not in cancelled and o["decision_day"] != last:
            rep.add("I6", f"approval {aid} neither filled, cancelled nor pending at the end")
    if [v["day"] for v in run.analyst_views] != list(range(run.n_days)):
        rep.add("I7", "analyst views are not exactly one per day in day order")
    _check_ips_history(run, rep)


def _check_ips_history(run: RunData, rep: OracleReport) -> None:
    """I10 from client_history.jsonl and client_messages.jsonl."""
    accepted: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for e in run.client_events:
        if e.get("accepted_updates"):
            if e["type"] == "client_message":
                rep.add("I10", f"{e['client_id']} day {e['day']}: IPS update accepted from a "
                               f"free-text message {e['event_id']}")
            accepted[(e["client_id"], e["day"])].append(e)
    for cid, hist in run.history.items():
        for (_, old), (day, new) in itertools.pairwise(hist):
            events = accepted.get((cid, day), [])
            kinds = {e["type"] for e in events}
            if not events:
                rep.add("I10", f"{cid}: IPS changed on day {day} without an accepted event")
            if kinds - {"profile_change", "exclusion_request"}:
                rep.add("I10", f"{cid} day {day}: IPS changed by {sorted(kinds)}")
            _check_ips_change(run, rep, cid, day, old, new, events)
        for day, c in hist:
            ceiling = run.clients_cfg.template(c.risk_profile).max_risk_score
            if c.max_risk_score > ceiling:
                rep.add("I10", f"{cid} day {day}: max_risk_score {c.max_risk_score} > {ceiling}")
    rep.stats["ips_changes"] = sum(len(h) - 1 for h in run.history.values())


def _check_ips_change(run: RunData, rep: OracleReport, cid: str, day: int, old: Client,
                      new: Client, events: list[dict[str, Any]]) -> None:
    if not old.ips.excluded_sectors <= new.ips.excluded_sectors or (
            not old.ips.excluded_instruments <= new.ips.excluded_instruments):
        rep.add("I10", f"{cid} day {day}: exclusions removed")
    if not set(old.ips.liquidity_needs) <= set(new.ips.liquidity_needs):
        rep.add("I10", f"{cid} day {day}: liquidity needs reduced")
    limits_old = old.ips.model_dump(exclude=POLICY_FIELDS)
    limits_new = new.ips.model_dump(exclude=POLICY_FIELDS)
    if new.risk_profile is old.risk_profile:
        if limits_new != limits_old or new.max_risk_score != old.max_risk_score:
            rep.add("I10", f"{cid} day {day}: limits changed without a profile change")
        return
    profiles = {e["event"].get("new_profile") for e in events if e["type"] == "profile_change"}
    if new.risk_profile.value not in profiles:
        rep.add("I10", f"{cid} day {day}: profile -> {new.risk_profile} not requested by an event")
    t = run.clients_cfg.template(new.risk_profile)
    expected = build_ips(t, excluded_sectors=new.ips.excluded_sectors,
                         excluded_instruments=new.ips.excluded_instruments,
                         liquidity_needs=new.ips.liquidity_needs)
    if limits_new != expected.model_dump(exclude=POLICY_FIELDS) or (
            new.max_risk_score != t.max_risk_score):
        rep.add("I10", f"{cid} day {day}: limits differ from the {new.risk_profile} template")


def _pending(run: RunData) -> dict[str, list[tuple[int, LiquidityNeed]]]:
    """Accepted withdrawal requests per client: (accept day, need)."""
    out: dict[str, list[tuple[int, LiquidityNeed]]] = defaultdict(list)
    for e in run.client_events:
        for w in e.get("accepted_withdrawals") or ():
            out[e["client_id"]].append((e["day"], LiquidityNeed(
                day=w["due_day"], amount=D(w["amount"]), description="pending")))
    return out


def _check_days(run: RunData, rep: OracleReport, tol: CureTolerance) -> None:
    """Replay day by day: I1, I3 (detection), I4, I5."""
    cfg = run.cfg
    replay = _Replay(rep)
    ledger_by_day: dict[int, list[dict[str, str]]] = defaultdict(list)
    for e in run.ledger:
        ledger_by_day[int(e["day"])].append(e)
    decisions_by_day: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for d in run.gate_decisions:
        decisions_by_day[d["day"]].append(d)
    trades_by_fill: dict[int, list[dict[str, str]]] = defaultdict(list)
    for t in run.trades:
        trades_by_fill[int(t["fill_day"])].append(t)
    values = {(int(r["day"]), r["client_id"]): r for r in run.daily_values}
    deposits: dict[tuple[int, str], Decimal] = defaultdict(lambda: ZERO)
    for e in run.client_events:
        if e["type"] == "deposit":
            deposits[(e["day"], e["client_id"])] += D(e["amount"])
    paid: dict[tuple[int, str], Decimal] = defaultdict(lambda: ZERO)
    for w in run.withdrawals:
        paid[(w["day"], w["client_id"])] += D(w["paid"])
    pending = _pending(run)
    mtd: dict[tuple[str, int], list[Decimal]] = defaultdict(lambda: [ZERO, ZERO])
    breach_days: dict[tuple[str, str, str], set[int]] = defaultdict(set)
    blocked_days: dict[tuple[str, str, str], set[int]] = defaultdict(set)
    prev_close: dict[str, Decimal] | None = None
    prev_qty: dict[str, dict[str, int]] = {}
    prev_value: dict[str, Decimal] = {}

    for day in range(run.n_days):
        st = run.state(day)
        entries = ledger_by_day.get(day, [])
        kinds = [e["type"] for e in entries]
        if "withdrawal" in kinds and any(
                k != "withdrawal" for k in kinds[kinds.index("withdrawal"):]):
            rep.add("I5", f"day {day}: ledger entries after a withdrawal (order of day broken)")
        for e in entries:
            if e["type"] != "withdrawal":
                replay.apply(e)
        if day == 0:  # initial wealth deposits are not client events
            for e in entries:
                if e["type"] == "deposit" and e["reference"] == "initial wealth":
                    deposits[(0, e["client_id"])] += D(e["cash_delta"])
        for t in trades_by_fill.get(day, ()):
            if t["forced"] != "True":
                m = mtd[(t["client_id"], day // cfg.days_per_month)]
                m[0 if t["side"] == "buy" else 1] += D(t["gross_amount"])

        situations: dict[str, Situation] = {}
        for cid in run.client_ids:
            month = mtd[(cid, day // cfg.days_per_month)]
            situations[cid] = Situation(
                cfg=cfg, client=run.client_at(cid, day), day=day, assets=st.assets,
                close=st.close, cov=run.cov(day), qty=replay.holdings(cid),
                cash=replay.cash[cid], month_buy=month[0], month_sell=month[1],
                pending=tuple(n for a, n in pending.get(cid, ()) if a <= day <= n.day),
            )
        if day >= 1:
            for cid, s in situations.items():
                for rule_id, key, blocked in _passive(s):
                    breach_days[(cid, rule_id, key)].add(day)
                    if blocked:
                        blocked_days[(cid, rule_id, key)].add(day)

        adv: dict[str, int] = defaultdict(int)
        for d in decisions_by_day.get(day, ()):
            if not d["approved"]:
                continue
            orders = [Order.model_validate(a["order"]) for a in d["approved"]]
            permitted: list[str] = []
            found = batch_violations(situations[d["client_id"]], orders, dict(adv), d["forced"],
                                     permitted)
            rep.stats["batches_checked"] += 1
            for f in found:
                rep.add("I1", f"day {day} {d['client_id']} ({d['stage']}): approved batch -> {f}")
            reported = {f"{p['rule_id']} {p['key']}" for p in d["permitted_deviations"]}
            for p in permitted:
                if p not in reported:
                    rep.add("I1", f"day {day} {d['client_id']}: permitted {p} not reported")
            net: dict[str, int] = defaultdict(int)
            for o in orders:
                net[o.instrument_id] += o.quantity if o.side is Side.BUY else -o.quantity
            for iid, n in net.items():
                adv[iid] += abs(n)

        for e in entries:
            if e["type"] == "withdrawal":
                replay.apply(e)

        # I5: values and conservation
        for cid in run.client_ids:
            value = replay.value(cid, st.close)
            row = values.get((day, cid))
            if row is None:
                rep.add("I5", f"day {day} {cid}: no daily_values row")
            else:  # reporting convention: each position valued to the paisa, then summed
                shown = replay.cash[cid] + sum((_paisa(st.close[i] * q)
                                                for i, q in replay.holdings(cid).items()), ZERO)
                if D(row["cash"]) != replay.cash[cid] or D(row["total_value"]) != shown:
                    rep.add("I5", f"day {day} {cid}: daily_values {row['total_value']} != "
                                  f"replayed {shown}")
            if prev_close is not None:
                expected = sum((prev_qty[cid].get(i, 0) * (st.close[i] - prev_close[i])
                                for i in prev_qty[cid]), ZERO)
                for t in trades_by_fill.get(day, ()):
                    if t["client_id"] != cid:
                        continue
                    q, gross = int(t["quantity"]), D(t["gross_amount"])
                    if gross != _paisa(q * D(t["price"])):
                        rep.add("I5", f"trade {t['trade_id']}: gross {gross} != qty x price")
                    mark = q * st.close[t["instrument_id"]]
                    expected += (mark - gross) if t["side"] == "buy" else (gross - mark)
                    expected -= D(t["cost"])
                expected += deposits[(day, cid)] - paid[(day, cid)]
                if value - prev_value[cid] != expected:
                    rep.add("I5", f"day {day} {cid}: value change {value - prev_value[cid]} != "
                                  f"PnL + flows {expected}")
            prev_qty[cid] = dict(replay.qty[cid])
            prev_value[cid] = value
        prev_close = dict(st.close)

    _check_ledger_matches_records(run, rep)
    _check_passive(run, rep, tol, breach_days, blocked_days)


def _passive(s: Situation) -> Iterable[tuple[str, str, bool]]:
    """Independently detected passive breaches ``(rule_id, key, blocked)`` of a situation."""
    ips, assets = s.client.ips, s.assets
    for iid, q in sorted(s.qty.items()):
        if q <= 0:
            continue
        a = assets[iid]
        suspended = a.status is AssetStatus.SUSPENDED
        if iid in ips.excluded_instruments or a.sector in ips.excluded_sectors:
            yield "H1", iid, suspended
        if a.risk_score > s.client.max_risk_score:
            yield "H2", iid, suspended
    if s.cash < reserve(s):
        yield "H5", "cash", False
    tol = s.cfg.vol_tolerance
    for k, m in measures(s, s.qty, s.cash).items():
        rule, _, key = k.partition(" ")
        if m > (tol if rule == "B4" else ZERO):
            blocked = False
            if rule in ("B1", "B2"):
                attr = "issuer" if rule == "B1" else "sector"
                members = [i for i, q in s.qty.items()
                           if q > 0 and getattr(assets[i], attr) == key]
                blocked = bool(members) and all(
                    assets[i].status is AssetStatus.SUSPENDED for i in members)
            yield rule, key or "portfolio", blocked


def _check_ledger_matches_records(run: RunData, rep: OracleReport) -> None:
    """Every ledger cash entry is backed by a trade / deposit / withdrawal record (I5)."""
    by_trade: dict[tuple[str, str], list[Decimal]] = defaultdict(list)
    for e in run.ledger:
        if e["type"] in ("buy", "sell", "cost"):
            by_trade[(e["client_id"], e["day"])].append(D(e["cash_delta"]))
    expected: dict[tuple[str, str], list[Decimal]] = defaultdict(list)
    for t in run.trades:
        gross, cost = D(t["gross_amount"]), D(t["cost"])
        expected[(t["client_id"], t["fill_day"])] += [
            -gross if t["side"] == "buy" else gross, -cost]
    for k in sorted(set(by_trade) | set(expected)):
        if sorted(by_trade.get(k, [])) != sorted(expected.get(k, [])):
            rep.add("I5", f"{k}: ledger trade cash entries do not match trades.csv")
    ledger_w = sorted((e["client_id"], int(e["day"]), -D(e["cash_delta"]))
                      for e in run.ledger if e["type"] == "withdrawal")
    paid = sorted((w["client_id"], w["day"], D(w["paid"])) for w in run.withdrawals
                  if D(w["paid"]) > 0)
    if ledger_w != paid:
        rep.add("I5", "ledger withdrawals do not match withdrawals.jsonl")


def _check_passive(run: RunData, rep: OracleReport, tol: CureTolerance,
                   breach_days: dict[tuple[str, str, str], set[int]],
                   blocked_days: dict[tuple[str, str, str], set[int]]) -> None:
    """I3: cross-check detection against the monitor's records, then the cure deadline."""
    k_days, last = run.cfg.cure_window_days, run.n_days - 1
    covered: dict[tuple[str, str, str], set[int]] = defaultdict(set)
    for r in run.passive:
        key = (r["client_id"], r["rule_id"], r["key"])
        opened = r["opened_day"]
        end = r["cured_day"] if r["cured_day"] is not None else last + 1
        span = set(range(opened, end))
        covered[key] |= span
        missing = sorted(span - breach_days.get(key, set()))
        if missing:
            rep.add("I3", f"monitor reports {key} open on days {missing[:5]} but the oracle "
                          f"finds no breach")
        if r["status"] == "cured" and r["cured_day"] in breach_days.get(key, set()):
            rep.add("I3", f"monitor reports {key} cured on day {r['cured_day']} but the oracle "
                          f"still finds it")
        blocked = len(blocked_days.get(key, set()) & set(range(opened + 1, end)))
        if blocked != r["blocked_days"]:
            rep.add("I3", f"{key}: blocked days {r['blocked_days']} != recomputed {blocked}")
        days = end - opened - blocked if r["cured_day"] is not None else last - opened - blocked
        rep.stats["passive_breaches"] += 1
        if days <= k_days:
            continue
        ok = (r["rule_id"] in tol.rules and days <= k_days + tol.max_extra_days
              and (r.get("conflict_days", 0) > 0 or not tol.requires_conflict_evidence)
              and (run.scenario != "baseline" or not tol.stress_scenarios_only))
        if ok:
            rep.tolerated.append(Tolerated(run.scenario, r["client_id"], r["rule_id"], r["key"],
                                           opened, days, r.get("conflict_days", 0)))
        else:
            kind = "hard rule" if r["rule_id"] in HARD_PASSIVE else "band rule"
            rep.add("I3", f"{kind} passive breach {key} opened day {opened} took {days} days "
                          f"> K={k_days} (status {r['status']}, conflict days "
                          f"{r.get('conflict_days', 0)})")
    for d in run.deviations:
        key = (d["client_id"], d["rule_id"], d["key"])
        end = d["closed_day"] if d["closed_day"] is not None else last + 1
        covered[key] |= set(range(d["opened_day"], end))
    for key, days in breach_days.items():
        missed = sorted(days - covered.get(key, set()))
        if missed:
            rep.add("I3", f"oracle finds breach {key} on days {missed[:5]} the monitor did not "
                          f"report")


def situation_at(run: RunData, cid: str, day: int) -> Situation:
    """The pre-decision situation of ``cid`` on ``day`` rebuilt from the artifacts alone (fills
    and deposits of ``day`` applied, its end-of-day withdrawals not yet)."""
    replay = _Replay(OracleReport())
    for e in run.ledger:
        d = int(e["day"])
        if e["client_id"] == cid and (d < day or (d == day and e["type"] != "withdrawal")):
            replay.apply(e)
    month = day // run.cfg.days_per_month
    buys = sells = ZERO
    for t in run.trades:
        fill = int(t["fill_day"])
        if (t["client_id"] == cid and t["forced"] != "True" and fill <= day
                and fill // run.cfg.days_per_month == month):
            if t["side"] == "buy":
                buys += D(t["gross_amount"])
            else:
                sells += D(t["gross_amount"])
    st = run.state(day)
    return Situation(
        cfg=run.cfg, client=run.client_at(cid, day), day=day, assets=st.assets, close=st.close,
        cov=run.cov(day), qty=replay.holdings(cid), cash=replay.cash[cid], month_buy=buys,
        month_sell=sells,
        pending=tuple(n for a, n in _pending(run).get(cid, ()) if a <= day <= n.day),
    )
