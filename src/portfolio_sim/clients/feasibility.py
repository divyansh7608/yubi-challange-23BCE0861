"""Static IPS feasibility check: can an IPS's target allocation be reached at all?

An IPS is *infeasible* if some asset class with a positive target cannot be filled to that target
using only instruments the client may buy, without breaking an issuer (B1) or sector (B2) limit.
The client generator uses this to reject exclusion sets and profile changes that would leave a
client with an unreachable policy.

For each asset class ``c`` with ``target > 0`` (except CASH, which raw cash always satisfies):

* eligible instruments: class ``c``, ``risk_score <= max_risk_score``, sector and id not excluded,
  status active;
* capacity(c) = sum over sectors s of min(sector_cap(s), sum over issuers i in s of issuer_cap(i)),
  where the caps are the IPS limits, or 1 for ``exempt_sectors`` (sovereign debt, cash);
* problem if capacity(c) < target(c).

This is a *necessary* condition only: it looks at one asset class at a time and ignores that an
issuer/sector can span classes (e.g. BANKCO bond + BANKCO equity share one issuer limit). It uses
the asset state passed in (day 0 at onboarding); later downgrades are passive breaches (Phase 5).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping
from decimal import Decimal

from portfolio_sim.domain import IPS, Asset, AssetClass
from portfolio_sim.domain.money import ONE, ZERO


def eligible_assets(ips: IPS, max_risk_score: int, assets: Mapping[str, Asset]) -> list[Asset]:
    """Instruments this client may buy: active, within risk ceiling, not excluded."""
    return [
        a
        for a in assets.values()
        if a.is_tradable_for_buy
        and a.risk_score <= max_risk_score
        and a.sector not in ips.excluded_sectors
        and a.id not in ips.excluded_instruments
    ]


def class_capacity(
    ips: IPS,
    max_risk_score: int,
    assets: Mapping[str, Asset],
    exempt_sectors: Collection[str],
    asset_class: AssetClass,
) -> Decimal:
    """Maximum weight reachable in ``asset_class`` under issuer/sector limits (see module doc)."""
    issuers_by_sector: dict[str, set[str]] = defaultdict(set)
    for a in eligible_assets(ips, max_risk_score, assets):
        if a.asset_class is asset_class:
            issuers_by_sector[a.sector].add(a.issuer)
    total = ZERO
    for sector, issuers in issuers_by_sector.items():
        if sector in exempt_sectors:
            total += ONE
        else:
            total += min(ips.max_sector_weight, ips.max_issuer_weight * len(issuers))
    return min(total, ONE)


def ips_feasibility_problems(
    ips: IPS,
    max_risk_score: int,
    assets: Mapping[str, Asset],
    exempt_sectors: Collection[str],
) -> list[str]:
    """Human-readable reasons why ``ips`` is unreachable for this client; empty if feasible."""
    problems: list[str] = []
    for cls in AssetClass:
        target = ips.bands[cls].target
        if cls is AssetClass.CASH or target <= ZERO:
            continue
        cap = class_capacity(ips, max_risk_score, assets, exempt_sectors, cls)
        if cap < target:
            problems.append(
                f"{cls}: target {target} exceeds reachable capacity {cap} "
                f"(max_risk_score={max_risk_score}, exclusions applied)"
            )
    return problems


def is_feasible(
    ips: IPS,
    max_risk_score: int,
    assets: Mapping[str, Asset],
    exempt_sectors: Collection[str],
) -> bool:
    """True iff :func:`ips_feasibility_problems` reports nothing."""
    return not ips_feasibility_problems(ips, max_risk_score, assets, exempt_sectors)
