"""Independent re-implementation of the compliance rules (BUILD_PLAN A3) for test oracles.

Nothing here imports the gate's rule classes, projection, weight helpers or risk model: every
measure is recomputed from the definitions, so a bug in ``portfolio_sim.compliance`` cannot hide
itself. Used by the gate property tests (``tests/unit/test_gate_properties.py``) and by the
full-run artifact oracle (``tests/oracle/run_oracle.py``).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_FLOOR, ROUND_HALF_EVEN, Decimal

import numpy as np

from portfolio_sim.compliance import ComplianceConfig
from portfolio_sim.domain import Asset, AssetClass, AssetStatus, Client, LiquidityNeed, Order, Side

D = Decimal
ZERO = D(0)


def _paisa(x: Decimal) -> Decimal:
    return x.quantize(D("0.01"), rounding=ROUND_HALF_EVEN)


@dataclass(frozen=True)
class Cov:
    """Annualised covariance over ``ids`` (any source)."""

    ids: tuple[str, ...]
    matrix: np.ndarray

    def quad(self, values: Mapping[str, Decimal], total: Decimal) -> float:
        """w' Σ w for instrument values / total."""
        ids = [i for i, v in values.items() if v != 0]
        if not ids or total <= 0:
            return 0.0
        pos = {iid: k for k, iid in enumerate(self.ids)}
        wv = np.array([float(values[i] / total) for i in ids])
        idx = [pos[i] for i in ids]
        return float(wv @ self.matrix[np.ix_(idx, idx)] @ wv)


@dataclass
class Situation:
    """Everything a batch decision on ``day`` for one client may depend on."""

    cfg: ComplianceConfig
    client: Client
    day: int
    assets: Mapping[str, Asset]
    close: Mapping[str, Decimal]
    cov: Cov
    qty: dict[str, int]
    cash: Decimal
    month_buy: Decimal = ZERO
    month_sell: Decimal = ZERO
    pending: Sequence[LiquidityNeed] = field(default_factory=tuple)


def reserve(s: Situation) -> Decimal:
    """H5 reserve: liquidity needs + pending withdrawals due in [day, day + horizon]."""
    horizon = range(s.day, s.day + s.cfg.reserve_horizon_days + 1)
    return sum((n.amount for n in s.client.ips.liquidity_needs if n.day in horizon), ZERO) + sum(
        (n.amount for n in s.pending if n.day in horizon), ZERO)


def volatility(s: Situation, qty: Mapping[str, int], cash: Decimal) -> float:
    """Portfolio volatility of ``qty`` + ``cash`` at the day's close."""
    values = {i: s.close[i] * q for i, q in qty.items() if q != 0}
    total = cash + sum(values.values(), ZERO)
    return math.sqrt(max(0.0, s.cov.quad(values, total)))


def measures(s: Situation, qty: Mapping[str, int], vcash: Decimal) -> dict[str, Decimal]:
    """Band measures (``"B1 <issuer>"``, ``"B2 <sector>"``, ``"B3 <class>:min|max"``, ``"B4"``);
    > 0 means a breach of that size."""
    cfg, ips, assets = s.cfg, s.client.ips, s.assets
    values = {i: s.close[i] * q for i, q in qty.items() if q != 0}
    total = vcash + sum(values.values(), ZERO)
    m: dict[str, Decimal] = {}
    if total > 0:
        by_issuer: dict[str, Decimal] = defaultdict(lambda: ZERO)
        by_sector: dict[str, Decimal] = defaultdict(lambda: ZERO)
        for i, v in values.items():
            if assets[i].sector not in cfg.concentration_exempt_sectors:
                by_issuer[assets[i].issuer] += v
                by_sector[assets[i].sector] += v
        for k, v in by_issuer.items():
            m[f"B1 {k}"] = max(ZERO, v / total - ips.max_issuer_weight)
        for k, v in by_sector.items():
            m[f"B2 {k}"] = max(ZERO, v / total - ips.max_sector_weight)
        vol = math.sqrt(max(0.0, s.cov.quad(values, total)))
        m["B4"] = max(ZERO, D(repr(vol)) - ips.max_portfolio_volatility)
    earmark = min(reserve(s), max(vcash, ZERO))
    investable = total - earmark
    if investable > 0:
        per_class = {c: ZERO for c in AssetClass}
        per_class[AssetClass.CASH] = vcash - earmark
        for i, v in values.items():
            per_class[assets[i].asset_class] += v
        for c, v in per_class.items():
            wgt = v / investable
            m[f"B3 {c}:max"] = max(ZERO, wgt - ips.bands[c].max)
            m[f"B3 {c}:min"] = max(ZERO, ips.bands[c].min - wgt)
    return m


def batch_violations(
    s: Situation, approved: Sequence[Order], adv_before: Mapping[str, int], forced: bool,
    permitted: list[str] | None = None,
) -> list[str]:
    """Every rule broken by applying ``approved`` to the situation (empty = compliant).

    IPS precedence policy (forced only, config flags on): B3 ``class:min`` worsenings are
    allowed iff they are the only problems and each one is covered either by a strict fall of a
    breached B4, or by the batch selling some of an excluded / unsuitable holding of that very
    class. They are then appended to ``permitted`` instead of being reported."""
    cfg, client, ips = s.cfg, s.client, s.client.ips
    assets, close = s.assets, s.close
    out: list[str] = []

    ids = [o.order_id for o in approved]
    if len(set(ids)) != len(ids):
        out.append("dup order id")
    sides: dict[str, set[Side]] = defaultdict(set)
    delta: dict[str, int] = defaultdict(int)
    for o in approved:
        if o.client_id != client.client_id or o.decision_day != s.day or o.forced != forced:
            out.append(f"structural {o.order_id}")
        if o.instrument_id not in assets:
            out.append(f"unknown {o.instrument_id}")
            continue
        sides[o.instrument_id].add(o.side)
        delta[o.instrument_id] += o.quantity if o.side is Side.BUY else -o.quantity
    out += [f"both sides {i}" for i, sd in sides.items() if len(sd) > 1]

    for iid, d in delta.items():
        a = assets[iid]
        if d > 0:
            if iid in ips.excluded_instruments or a.sector in ips.excluded_sectors:
                out.append(f"H1 {iid}")
            if a.risk_score > client.max_risk_score:
                out.append(f"H2 {iid}")
            if a.status is not AssetStatus.ACTIVE:
                out.append(f"H6 buy {iid}")
        if d != 0 and a.status is AssetStatus.SUSPENDED:
            out.append(f"H6 suspended {iid}")
        cap = int((cfg.adv_max_fraction * a.avg_daily_volume).to_integral_value(ROUND_FLOOR))
        if abs(d) + adv_before.get(iid, 0) > cap:
            out.append(f"H7 {iid}")

    qty_after = dict(s.qty)
    for iid, d in delta.items():
        qty_after[iid] = qty_after.get(iid, 0) + d
    out += [f"H3 {i}" for i, q in qty_after.items() if q < 0]

    cash = s.cash
    rate = cfg.execution.cost_bps + cfg.execution.slippage_bps
    for o in approved:
        if o.instrument_id not in close:
            continue
        mult = 1 - cfg.price_buffer if o.side is Side.SELL else 1 + cfg.price_buffer
        notional = _paisa(close[o.instrument_id] * mult * o.quantity)
        cost = _paisa(notional * rate / 10000)
        cash += (notional - cost) if o.side is Side.SELL else -(notional + cost)
    if cash < 0:
        out.append("H4")
    if cash < reserve(s) and cash < s.cash:
        out.append("H5")

    vcash_after = s.cash - sum((close[i] * d for i, d in delta.items()), ZERO)
    mb, ma = measures(s, s.qty, s.cash), measures(s, qty_after, vcash_after)
    worsened = []
    for k in sorted(set(mb) | set(ma)):
        tol = cfg.vol_tolerance + D("1e-12") if k == "B4" else D("1e-24")
        if ma.get(k, ZERO) > mb.get(k, ZERO) + tol:
            worsened.append(k)
    b4_before, b4_after = mb.get("B4", ZERO), ma.get("B4", ZERO)
    b4_cure = (cfg.risk_ceiling_overrides_class_min and b4_before > cfg.vol_tolerance
               and b4_after < b4_before - cfg.vol_tolerance + D("1e-12"))
    hard_cured: set[str] = set()  # "B3 <class>:min" keys an H1/H2 sale may excuse
    if cfg.hard_cure_overrides_class_min:
        for iid, q in s.qty.items():
            a = assets[iid]
            banned = (iid in ips.excluded_instruments or a.sector in ips.excluded_sectors
                      or a.risk_score > client.max_risk_score)
            if q > 0 and banned and qty_after.get(iid, 0) < q:
                hard_cured.add(f"B3 {a.asset_class}:min")
    if (forced and worsened and not out
            and all(k.startswith("B3 ") and k.endswith(":min") for k in worsened)
            and all(b4_cure or k in hard_cured for k in worsened)):
        if permitted is not None:
            permitted.extend(worsened)
        worsened = []
    out += [f"worsened {k}" for k in worsened]

    if not forced:
        buys = sum((close[i] * d for i, d in delta.items() if d > 0), ZERO)
        sells = sum((close[i] * -d for i, d in delta.items() if d < 0), ZERO)
        t_before = min(s.month_buy, s.month_sell)
        t_after = min(s.month_buy + buys, s.month_sell + sells)
        total = s.cash + sum((close[i] * q for i, q in s.qty.items()), ZERO)
        if t_after > t_before and (total <= 0 or t_after / total > ips.max_monthly_turnover):
            out.append("B5")
    return out
