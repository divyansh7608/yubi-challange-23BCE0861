"""Rule-based Portfolio Manager: tilt class targets within IPS bands, rebalance on drift.

1. **Class targets** — IPS target + ``tilt * confidence * max_tilt`` for each non-cash class,
   clamped to ``[min + band_margin, max - band_margin]`` (never outside ``[min, max]``; a band
   narrower than two margins collapses to its target). Cash takes the remainder; if that pushes cash
   outside its own clamped band, the excess / shortfall is spread over the non-cash classes in
   proportion to their room. If even that is impossible, the plain IPS targets are used.
2. **Trigger** — hold unless some class weight is more than ``drift_threshold`` from its target, or
   the account holds a tradable instrument it is no longer allowed to buy (excluded / over its risk
   ceiling): such positions get target 0, i.e. are sold.
3. **Allocation inside a class** — first scale the existing eligible holdings of the class
   proportionally (keeps turnover low), then water-fill the rest equally over all eligible
   instruments ordered by (risk_score, id). Every instrument is capped by issuer and sector headroom
   (limit minus ``concentration_margin``, tracked across classes since an issuer can have both
   bonds and equity). Exempt sectors (sovereign, cash) have no cap. Value that cannot be placed stays
   in cash. Suspended positions cannot be traded and are kept as they are.
4. **Cash budget** — if the buys plus the price buffer and costs would leave cash below the earmarked
   reserve plus the cash band minimum, all buys are scaled down by the same factor.

Pure function of the request and config; no randomness, no seed-specific values.
"""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal

from portfolio_sim.agents.config import PortfolioManagerConfig
from portfolio_sim.agents.schemas import InstrumentInfo, MarketView, PMRequest, RebalanceDecision
from portfolio_sim.domain import IPS, AssetClass, AssetStatus, from_float
from portfolio_sim.domain.money import ONE, ZERO

_EPS = Decimal("0.01")


def class_targets(
    ips: IPS, view: MarketView, cfg: PortfolioManagerConfig
) -> dict[AssetClass, Decimal]:
    """Tilted class targets; every value inside the IPS band, summing to exactly 1."""
    bands = ips.bands

    def bounds(c: AssetClass) -> tuple[Decimal, Decimal]:
        b = bands[c]
        return min(b.min + cfg.band_margin, b.target), max(b.max - cfg.band_margin, b.target)

    conf = from_float(view.confidence)
    t: dict[AssetClass, Decimal] = {}
    for c in AssetClass:
        if c is AssetClass.CASH:
            continue
        lo, hi = bounds(c)
        raw = bands[c].target + from_float(view.tilt(c)) * conf * cfg.max_tilt
        t[c] = min(max(raw, lo), hi)
    cash = ONE - sum(t.values(), ZERO)
    c_lo, c_hi = bounds(AssetClass.CASH)
    residual = cash - min(max(cash, c_lo), c_hi)  # > 0: non-cash must take more
    if residual != ZERO:
        room = {
            c: (bounds(c)[1] - v) if residual > ZERO else (v - bounds(c)[0])
            for c, v in t.items()
        }
        total_room = sum(room.values(), ZERO)
        if total_room < abs(residual):
            return ips.target_weights()
        for c in t:
            t[c] += residual * room[c] / total_room
    t[AssetClass.CASH] = ONE - sum(t.values(), ZERO)
    return t


class _Allocator:
    """Target values per instrument under issuer / sector headroom (see module doc, step 3)."""

    def __init__(self, req: PMRequest, cfg: PortfolioManagerConfig) -> None:
        self.req = req
        self.total = req.total_value
        self.exempt = req.exempt_sectors
        m = cfg.concentration_margin
        self.issuer_cap = (req.ips.max_issuer_weight - m) * self.total
        self.sector_cap = (req.ips.max_sector_weight - m) * self.total
        self.alloc: dict[str, Decimal] = {}
        self.issuer_used: dict[str, Decimal] = defaultdict(lambda: ZERO)
        self.sector_used: dict[str, Decimal] = defaultdict(lambda: ZERO)

    def room(self, a: InstrumentInfo) -> Decimal | None:
        """Headroom for more of ``a`` (None = uncapped)."""
        if a.sector in self.exempt:
            return None
        return max(ZERO, min(self.issuer_cap - self.issuer_used[a.issuer],
                             self.sector_cap - self.sector_used[a.sector]))

    def give(self, a: InstrumentInfo, value: Decimal) -> Decimal:
        """Allocate up to ``value`` to ``a`` within headroom; returns what was allocated."""
        r = self.room(a)
        v = value if r is None else min(value, r)
        if v <= ZERO:
            return ZERO
        self.alloc[a.instrument_id] = self.alloc.get(a.instrument_id, ZERO) + v
        if a.sector not in self.exempt:
            self.issuer_used[a.issuer] += v
            self.sector_used[a.sector] += v
        return v

    def fill(self, cands: list[InstrumentInfo], held: dict[str, Decimal], amount: Decimal) -> None:
        """Place ``amount`` in ``cands``: proportional to holdings first, then water-fill."""
        base = {a.instrument_id: held[a.instrument_id] for a in cands
                if held.get(a.instrument_id, ZERO) > ZERO}
        base_total = sum(base.values(), ZERO)
        remaining = amount
        if base_total > ZERO:
            for a in cands:
                if a.instrument_id in base:
                    remaining -= self.give(a, amount * base[a.instrument_id] / base_total)
        active = [a for a in cands if self.room(a) is None or self.room(a) > ZERO]
        while remaining > _EPS and active:
            share = remaining / len(active)
            still: list[InstrumentInfo] = []
            for a in active:
                r = self.room(a)
                remaining -= self.give(a, share)
                if r is None or r > share:
                    still.append(a)
            if len(still) == len(active):
                break
            active = still


def _allocate(req: PMRequest, targets: dict[AssetClass, Decimal],
              cfg: PortfolioManagerConfig) -> dict[str, Decimal]:
    info = {i.instrument_id: i for i in req.instruments}
    held = {p.instrument_id: p.value for p in req.positions if p.quantity != 0}
    earmarked = min(req.reserve, max(req.cash, ZERO))
    investable = req.total_value - earmarked
    al = _Allocator(req, cfg)
    fixed_by_class: dict[AssetClass, Decimal] = defaultdict(lambda: ZERO)
    for iid, v in sorted(held.items()):
        a = info.get(iid)
        if a is None or a.status is AssetStatus.SUSPENDED:
            al.alloc[iid] = v  # cannot trade: keep as is
            if a is not None:
                fixed_by_class[a.asset_class] += v
                if a.sector not in al.exempt:
                    al.issuer_used[a.issuer] += v
                    al.sector_used[a.sector] += v
    for cls in AssetClass:
        amount = targets[cls] * investable - fixed_by_class[cls]
        if amount <= ZERO:
            continue
        cands = sorted(
            (a for a in info.values() if a.asset_class is cls and a.eligible
             and a.instrument_id not in al.alloc),
            key=lambda a: (a.risk_score, a.instrument_id),
        )
        if cls is AssetClass.CASH:
            # Keep existing cash-like funds up to the class amount; the rest stays raw cash.
            for a in cands:
                if held.get(a.instrument_id, ZERO) > ZERO and amount > ZERO:
                    amount -= al.give(a, min(held[a.instrument_id], amount))
            continue
        al.fill(cands, held, amount)
    _fit_cash_budget(req, al.alloc, held, earmarked, investable, info)
    return al.alloc


def _fit_cash_budget(req: PMRequest, alloc: dict[str, Decimal], held: dict[str, Decimal],
                     earmarked: Decimal, investable: Decimal,
                     info: dict[str, InstrumentInfo]) -> None:
    """Scale all buys down (in place) so cash after trading and costs stays above the floor."""
    cf = req.cost_fraction
    tradable = {iid for iid, a in info.items() if a.status is not AssetStatus.SUSPENDED}
    ids = (set(alloc) | set(held)) & tradable
    buys = sum((max(ZERO, alloc.get(i, ZERO) - held.get(i, ZERO)) for i in ids), ZERO)
    sells = sum((max(ZERO, held.get(i, ZERO) - alloc.get(i, ZERO)) for i in ids), ZERO)
    if buys <= ZERO:
        return
    floor = earmarked + req.ips.bands[AssetClass.CASH].min * investable
    available = req.cash + sells * (ONE - cf) - floor
    need = buys * (ONE + cf)
    if available >= need:
        return
    k = max(ZERO, available / need)
    for i in sorted(ids):
        cur, tgt = held.get(i, ZERO), alloc.get(i, ZERO)
        if tgt > cur:
            alloc[i] = cur + (tgt - cur) * k


def ineligible_positions(req: PMRequest) -> list[str]:
    """Held, tradable instruments the account may no longer buy (they get target 0)."""
    info = {i.instrument_id: i for i in req.instruments}
    return sorted(
        p.instrument_id for p in req.positions
        if p.quantity != 0 and p.instrument_id in info
        and not info[p.instrument_id].eligible
        and info[p.instrument_id].status is not AssetStatus.SUSPENDED
    )


def _weights(req: PMRequest, alloc: dict[str, Decimal]) -> dict[str, float]:
    return {iid: float(v / req.total_value) for iid, v in sorted(alloc.items()) if v > ZERO}


def target_allocation(
    req: PMRequest, targets: dict[AssetClass, Decimal], cfg: PortfolioManagerConfig
) -> dict[str, float]:
    """Target weight per instrument for the given class targets (steps 3 and 4 above)."""
    return _weights(req, _allocate(req, targets, cfg))


def buy_only_allocation(
    req: PMRequest, targets: dict[AssetClass, Decimal], cfg: PortfolioManagerConfig
) -> dict[str, float]:
    """Like :func:`target_allocation`, but eligible holdings are never reduced: only new cash is
    invested towards the targets. Ineligible positions are still sold (target 0)."""
    info = {i.instrument_id: i for i in req.instruments}
    held = {p.instrument_id: p.value for p in req.positions if p.quantity != 0}
    sell = set(ineligible_positions(req))
    alloc = _allocate(req, targets, cfg)
    new = {iid: max(v, held.get(iid, ZERO)) for iid, v in alloc.items() if iid not in sell}
    for iid, v in held.items():
        if iid not in sell:
            new[iid] = max(v, new.get(iid, ZERO))
    earmarked = min(req.reserve, max(req.cash, ZERO))
    _fit_cash_budget(req, new, held, earmarked, req.total_value - earmarked, info)
    return _weights(req, new)


def rebalance_decision(req: PMRequest, cfg: PortfolioManagerConfig) -> RebalanceDecision:
    """The rule-based answer to a :class:`PMRequest`."""
    if req.total_value <= ZERO:
        return RebalanceDecision(action="hold", rationale="empty account")
    targets = class_targets(req.ips, req.view, cfg)
    ineligible = ineligible_positions(req)
    drift = max((abs(req.class_weights.get(c, ZERO) - targets[c]) for c in AssetClass),
                default=ONE)
    if drift <= cfg.drift_threshold and not ineligible:
        return RebalanceDecision(action="hold", rationale=f"max class drift {drift:.4f} in range")
    weights = target_allocation(req, targets, cfg)
    why = f"max class drift {drift:.4f}"
    if ineligible:
        why += f"; selling ineligible {ineligible}"
    return RebalanceDecision(action="rebalance", target_weights=weights,
                             rationale=f"{why}; view {req.view.regime}")
