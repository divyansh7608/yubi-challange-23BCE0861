"""ComplianceMonitor: daily detection of *passive* breaches and their cure clock.

Active vs passive breach:

* **Active** = a trade that creates or worsens a violation. Impossible by construction: every trade
  needs an approval from the ComplianceGate, which checks the projected post-batch state.
* **Passive** = a violation present without any trade causing it: prices drift a portfolio out of a
  band, a held bond is downgraded above the client's risk ceiling, the client's profile changes,
  a new exclusion or withdrawal request arrives. The monitor finds these every day with the *same*
  rule code and measures the gate uses (hard-rule ``passive`` checks for H1/H2/H5, band measures
  > 0 for B1-B4), proposes forced corrective orders (see :mod:`.corrective`) that go through
  ``ComplianceGate.review_forced``, and tracks how long each breach stays open.

A breach is identified by ``(client_id, rule_id, key)``. It is *cured* on the first scan where it is
absent; cure time = cure day - open day. A breach is *blocked* on a day when curing it needs a
SUSPENDED instrument (no trading is possible); blocked days pause the clock. ``overdue(day)``
lists open breaches older than ``cure_window_days`` (K) net of blocked days.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from portfolio_sim.domain import AssetStatus, Client, Order, Portfolio, to_money
from portfolio_sim.domain.money import ZERO

from .config import ComplianceConfig
from .context import AccountContext, MarketContext, reserve_required
from .corrective import corrective_orders
from .projection import ProjectedState, state_of
from .rules import BandRule, HardRule, Rule, RuleContext, default_rules
from .violations import PassiveBreach


@dataclass
class OpenBreach:
    """Tracker entry for a breach that has not been cured yet."""

    client_id: str
    rule_id: str
    key: str
    opened_day: int
    last_seen_day: int
    blocked_days: int = 0

    def age(self, day: int) -> int:
        """Trading days open on ``day``, excluding blocked days."""
        return day - self.opened_day - self.blocked_days


class CureRecord(BaseModel):
    """A cured breach (for reporting mean/max cure time)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    client_id: str
    rule_id: str
    key: str
    opened_day: int
    cured_day: int
    blocked_days: int

    @property
    def cure_days(self) -> int:
        """Trading days from detection to cure, net of blocked days."""
        return self.cured_day - self.opened_day - self.blocked_days


class ComplianceMonitor:
    """Detects passive breaches, proposes forced corrections, tracks cure times."""

    def __init__(self, config: ComplianceConfig, rules: tuple[Rule, ...] | None = None) -> None:
        self._config = config
        self._rules = rules if rules is not None else default_rules()
        self._open: dict[tuple[str, str, str], OpenBreach] = {}
        self._cured: list[CureRecord] = []

    def _context(
        self, client: Client, market: MarketContext, account: AccountContext
    ) -> RuleContext:
        return RuleContext(
            market=market,
            account=account,
            config=self._config,
            reserve=reserve_required(client, market.day, account, self._config),
            adv_used={},
            forced=True,
        )

    def _blocked(self, state: ProjectedState, rule_id: str, key: str, market: MarketContext
                 ) -> bool:
        assets = market.state.assets

        def suspended(iid: str) -> bool:
            return assets[iid].status is AssetStatus.SUSPENDED

        if rule_id in ("H1", "H2"):
            return suspended(key)
        if rule_id in ("B1", "B2"):
            attr = "issuer" if rule_id == "B1" else "sector"
            members = [i for i in state.quantities if getattr(assets[i], attr) == key]
            return bool(members) and all(suspended(i) for i in members)
        return False

    def detect(
        self, portfolio: Portfolio, client: Client, market: MarketContext,
        account: AccountContext | None = None,
    ) -> tuple[PassiveBreach, ...]:
        """Passive breaches in ``portfolio`` on ``market.day`` (pure; no tracker update)."""
        account = account or AccountContext()
        ctx = self._context(client, market, account)
        state = state_of(portfolio, market.state)
        day = market.day
        found: list[PassiveBreach] = []
        for rule in self._rules:
            if isinstance(rule, HardRule):
                for v in rule.passive(state, client, ctx):
                    if rule.rule_id == "H5":
                        measure = to_money(ctx.reserve - state.cash)
                    else:
                        measure = state.valuation.values.get(v.key, ZERO)
                    found.append(PassiveBreach(
                        client_id=client.client_id, rule_id=rule.rule_id, key=v.key, day=day,
                        measure=max(measure, ZERO), reason=v.reason,
                        blocked=self._blocked(state, rule.rule_id, v.key, market),
                    ))
            elif isinstance(rule, BandRule):
                for key, m in sorted(rule.measures(state, client, ctx).items()):
                    if m > rule.tolerance(ctx):
                        found.append(PassiveBreach(
                            client_id=client.client_id, rule_id=rule.rule_id, key=key, day=day,
                            measure=m, reason=f"{rule.description} breach on {key}: {m:.6f}",
                            blocked=self._blocked(state, rule.rule_id, key, market),
                        ))
        return tuple(found)

    def scan(
        self, portfolio: Portfolio, client: Client, market: MarketContext,
        account: AccountContext | None = None,
    ) -> tuple[PassiveBreach, ...]:
        """Detect breaches and update the cure tracker for this client (call once per day)."""
        breaches = self.detect(portfolio, client, market, account)
        day = market.day
        current = set()
        for b in breaches:
            k = (b.client_id, b.rule_id, b.key)
            current.add(k)
            entry = self._open.get(k)
            if entry is None:
                entry = self._open[k] = OpenBreach(b.client_id, b.rule_id, b.key, day, day)
            elif entry.last_seen_day != day:
                entry.last_seen_day = day
                if b.blocked:
                    entry.blocked_days += 1
        for k in sorted(self._open):
            if k[0] == client.client_id and k not in current:
                e = self._open.pop(k)
                self._cured.append(CureRecord(
                    client_id=e.client_id, rule_id=e.rule_id, key=e.key,
                    opened_day=e.opened_day, cured_day=day, blocked_days=e.blocked_days,
                ))
        return breaches

    def corrective_orders(
        self, portfolio: Portfolio, client: Client, market: MarketContext,
        account: AccountContext | None = None,
    ) -> list[Order]:
        """Forced orders (``source="monitor"``) for the orchestrator to pass to
        ``ComplianceGate.review_forced``. Empty if there is nothing to cure."""
        account = account or AccountContext()
        if not self.detect(portfolio, client, market, account):
            return []
        ctx = self._context(client, market, account)
        return corrective_orders(state_of(portfolio, market.state), client, ctx)

    def open_breaches(self) -> tuple[OpenBreach, ...]:
        """Breaches not cured yet, sorted by key."""
        return tuple(self._open[k] for k in sorted(self._open))

    def overdue(self, day: int) -> tuple[OpenBreach, ...]:
        """Open breaches older than K trading days (net of blocked days) on ``day``."""
        k = self._config.cure_window_days
        return tuple(b for b in self.open_breaches() if b.age(day) > k)

    @property
    def cure_records(self) -> tuple[CureRecord, ...]:
        """Every cured breach, in cure order."""
        return tuple(self._cured)
