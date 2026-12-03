"""Seeded generator for the client population (onboarding state at day 0).

Per client (ids ``C001``...): a risk profile (exact counts from ``profile_mix``, shuffled), the
profile's ``max_risk_score`` and IPS template from config, an initial wealth in the profile's range,
optional exclusions (weighted candidates, each kept only if the IPS stays feasible) and optional
scheduled liquidity needs sized as a fraction of wealth. No numbers here are policy: they all come
from :class:`~portfolio_sim.clients.config.ClientsConfig`.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Decimal

import numpy as np
from pydantic import BaseModel, ConfigDict

from portfolio_sim.domain import (
    IPS,
    Asset,
    Client,
    LiquidityNeed,
    PositiveMoney,
    RiskProfile,
    from_float,
    to_money,
)
from portfolio_sim.market.universe import Universe

from .config import ClientsConfig, ExclusionConfig, ProfileTemplate
from .feasibility import is_feasible

SECTOR = "sector"
INSTRUMENT = "instrument"


class ClientSetup(BaseModel):
    """A generated client plus the cash it is onboarded with on day 0."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    client: Client
    initial_wealth: PositiveMoney


# --- small deterministic helpers (shared with events.py) -----------------------------------


def amount_from_fraction(base: Decimal, fraction: float, unit: Decimal) -> Decimal:
    """``fraction * base`` rounded half-even to a whole multiple of ``unit`` (at least one unit)."""
    units = (base * from_float(fraction) / unit).to_integral_value(rounding=ROUND_HALF_EVEN)
    return to_money(max(units, Decimal(1)) * unit)


def weighted_order(weights: Sequence[float], rng: np.random.Generator) -> list[int]:
    """A random permutation of ``range(len(weights))`` favouring heavier items first.

    Weighted sampling without replacement (Efraimidis-Spirakis: sort by ``u ** (1 / w)``).
    Always consumes exactly ``len(weights)`` uniforms.
    """
    u = rng.random(len(weights))
    keys = [float(x) ** (1.0 / w) for x, w in zip(u, weights, strict=True)]
    return sorted(range(len(weights)), key=lambda i: (-keys[i], i))


def build_ips(
    template: ProfileTemplate,
    *,
    excluded_sectors: Iterable[str] = (),
    excluded_instruments: Iterable[str] = (),
    liquidity_needs: Iterable[LiquidityNeed] = (),
) -> IPS:
    """The template's IPS with client-specific exclusions/needs, fully re-validated."""
    data = template.ips.model_dump()
    data["excluded_sectors"] = frozenset(excluded_sectors)
    data["excluded_instruments"] = frozenset(excluded_instruments)
    data["liquidity_needs"] = tuple(liquidity_needs)
    return IPS.model_validate(data)


def pick_feasible_exclusion(
    template: ProfileTemplate,
    sectors: Collection[str],
    instruments: Collection[str],
    exclusions: ExclusionConfig,
    order: Iterable[int],
    assets: Mapping[str, Asset],
    exempt_sectors: Collection[str],
) -> tuple[str, str] | None:
    """First candidate (in ``order``) not yet excluded that keeps the IPS feasible, else None."""
    candidates = exclusions.candidates()
    for i in order:
        kind, cid, _ = candidates[i]
        if cid in (sectors if kind == SECTOR else instruments):
            continue
        new_s = {*sectors, cid} if kind == SECTOR else set(sectors)
        new_i = {*instruments, cid} if kind == INSTRUMENT else set(instruments)
        ips = build_ips(template, excluded_sectors=new_s, excluded_instruments=new_i)
        if is_feasible(ips, template.max_risk_score, assets, exempt_sectors):
            return kind, cid
    return None


def profile_counts(mix: Mapping[RiskProfile, float], count: int) -> dict[RiskProfile, int]:
    """Exact per-profile counts summing to ``count`` (largest-remainder method, enum-order ties)."""
    raw = {p: mix[p] * count for p in RiskProfile}
    counts = {p: math.floor(raw[p]) for p in RiskProfile}
    order = list(RiskProfile)
    by_remainder = sorted(order, key=lambda p: (-(raw[p] - counts[p]), order.index(p)))
    for p in by_remainder[: count - sum(counts.values())]:
        counts[p] += 1
    return counts


def _draw_wealth(template: ProfileTemplate, unit: Decimal, rng: np.random.Generator) -> Decimal:
    lo = int((template.wealth.min / unit).to_integral_value(rounding=ROUND_CEILING))
    hi = int((template.wealth.max / unit).to_integral_value(rounding=ROUND_FLOOR))
    return to_money(Decimal(int(rng.integers(lo, max(lo, hi) + 1))) * unit)


def _draw_liquidity_needs(
    config: ClientsConfig, wealth: Decimal, n_days: int, rng: np.random.Generator
) -> tuple[LiquidityNeed, ...]:
    liq = config.liquidity_needs
    has_needs = rng.random() < liq.client_share
    count = int(rng.integers(1, liq.max_count + 1)) if liq.max_count > 0 else 0
    if not has_needs or count == 0 or liq.earliest_day >= n_days:
        return ()
    days = sorted(int(d) for d in rng.integers(liq.earliest_day, n_days, size=count))
    fracs = rng.uniform(liq.amount_fraction.min, liq.amount_fraction.max, size=count)
    needs: list[LiquidityNeed] = []
    for day, frac in zip(days, fracs, strict=True):
        if needs and day - needs[-1].day < liq.min_gap_days:
            continue
        amount = amount_from_fraction(wealth, float(frac), config.amount_rounding)
        needs.append(LiquidityNeed(day=day, amount=amount, description="scheduled withdrawal"))
    return tuple(needs)


def _draw_exclusions(
    config: ClientsConfig, template: ProfileTemplate, assets: Mapping[str, Asset],
    rng: np.random.Generator,
) -> tuple[set[str], set[str]]:
    excl = config.exclusions
    candidates = excl.candidates()
    has_excl = rng.random() < excl.client_share
    k = int(rng.integers(1, excl.max_per_client + 1)) if excl.max_per_client > 0 else 0
    order = weighted_order([w for _, _, w in candidates], rng) if candidates else []
    sectors: set[str] = set()
    instruments: set[str] = set()
    if not has_excl:
        return sectors, instruments
    for _ in range(k):
        picked = pick_feasible_exclusion(
            template, sectors, instruments, excl, order, assets,
            config.concentration_exempt_sectors,
        )
        if picked is None:
            break
        kind, cid = picked
        (sectors if kind == SECTOR else instruments).add(cid)
    return sectors, instruments


def generate_clients(
    config: ClientsConfig, universe: Universe, *, rng: np.random.Generator, n_days: int
) -> tuple[ClientSetup, ...]:
    """Generate ``config.count`` clients from ``rng`` (use the generator stream of
    :func:`~portfolio_sim.clients.seeding.client_streams`). Assumes a validated config."""
    if n_days < 1:
        raise ValueError("n_days must be >= 1")
    assets = universe.assets
    counts = profile_counts(config.profile_mix, config.count)
    profiles = [p for p in RiskProfile for _ in range(counts[p])]
    profiles = [profiles[i] for i in rng.permutation(len(profiles))]
    width = max(3, len(str(config.count)))
    setups: list[ClientSetup] = []
    for n, profile in enumerate(profiles, start=1):
        template = config.template(profile)
        wealth = _draw_wealth(template, config.amount_rounding, rng)
        sectors, instruments = _draw_exclusions(config, template, assets, rng)
        needs = _draw_liquidity_needs(config, wealth, n_days, rng)
        ips = build_ips(
            template, excluded_sectors=sectors, excluded_instruments=instruments,
            liquidity_needs=needs,
        )
        client = Client(
            client_id=f"C{n:0{width}d}",
            name=f"Client {n:0{width}d}",
            risk_profile=profile,
            max_risk_score=template.max_risk_score,
            ips=ips,
        )
        setups.append(ClientSetup(client=client, initial_wealth=wealth))
    return tuple(setups)
