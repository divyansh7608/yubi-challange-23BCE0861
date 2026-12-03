"""Client-population configuration (``clients:`` section of ``config/simulation.yaml``).

All tunable numbers live in YAML: the profile -> ``max_risk_score`` mapping, IPS templates per
profile, wealth ranges, exclusion candidates, liquidity needs and event rates. This module only
validates them. Schema checks run on load; checks that need the instrument universe (do the
named sectors/instruments exist? is every template reachable?) run in
:func:`validate_clients_config`.
"""

from __future__ import annotations

import math
import string
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from portfolio_sim.config_io import floats_to_decimal, load_yaml
from portfolio_sim.domain import IPS, AssetClass, PositiveMoney, RiskProfile, from_float
from portfolio_sim.market.universe import Universe

from .feasibility import ips_feasibility_problems

Fraction = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
PositiveFraction = Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]
Rate = Annotated[float, Field(ge=0, allow_inf_nan=False)]
"""Expected events per client per year."""
Weight = Annotated[float, Field(gt=0, allow_inf_nan=False)]
"""Relative sampling weight of a candidate."""
NonEmptyStr = Annotated[str, Field(min_length=1)]

MESSAGE_PLACEHOLDERS: frozenset[str] = frozenset({"instrument", "sector"})
_MIX_TOL = 1e-9


class ClientConfigError(ValueError):
    """The client configuration is inconsistent with itself or with the universe."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FractionRange(_Frozen):
    """Closed range ``[min, max]`` of a fraction of wealth (both > 0)."""

    min: PositiveFraction
    max: PositiveFraction

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.min > self.max:
            raise ValueError(f"range min {self.min} > max {self.max}")
        return self


class DayRange(_Frozen):
    """Closed range ``[min, max]`` of a number of trading days (both >= 1)."""

    min: Annotated[int, Field(ge=1)]
    max: Annotated[int, Field(ge=1)]

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.min > self.max:
            raise ValueError(f"range min {self.min} > max {self.max}")
        return self


class WealthRange(_Frozen):
    """Initial-wealth range in INR (inclusive)."""

    min: PositiveMoney
    max: PositiveMoney

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.min > self.max:
            raise ValueError(f"wealth min {self.min} > max {self.max}")
        return self


class ProfileTemplate(_Frozen):
    """Per-profile suitability ceiling, wealth range and IPS template."""

    max_risk_score: Annotated[int, Field(ge=1, le=5)]
    wealth: WealthRange
    ips: IPS
    """Bands and limits only; exclusions and liquidity needs are generated per client."""

    @field_validator("ips", mode="before")
    @classmethod
    def _decimalise(cls, v: Any) -> Any:
        return floats_to_decimal(v) if isinstance(v, dict) else v

    @model_validator(mode="after")
    def _template_only(self) -> Self:
        ips = self.ips
        if ips.excluded_sectors or ips.excluded_instruments or ips.liquidity_needs:
            raise ValueError("IPS templates must not set exclusions or liquidity needs")
        return self


class ExclusionConfig(_Frozen):
    """Initial exclusions: share of clients with any, how many, and weighted candidates."""

    client_share: Fraction
    max_per_client: Annotated[int, Field(ge=0)]
    sectors: dict[NonEmptyStr, Weight] = Field(default_factory=dict)
    instruments: dict[NonEmptyStr, Weight] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _has_candidates(self) -> Self:
        if self.client_share > 0 and self.max_per_client > 0 and not self.candidates():
            raise ValueError("exclusions enabled but no sector/instrument candidates given")
        return self

    def candidates(self) -> list[tuple[str, str, float]]:
        """``(kind, id, weight)`` for every candidate; kind is ``"sector"`` or ``"instrument"``."""
        return [("sector", s, w) for s, w in self.sectors.items()] + [
            ("instrument", i, w) for i, w in self.instruments.items()
        ]


class LiquidityConfig(_Frozen):
    """Scheduled withdrawals written into the IPS at onboarding."""

    client_share: Fraction
    max_count: Annotated[int, Field(ge=0)]
    amount_fraction: FractionRange
    min_gap_days: Annotated[int, Field(ge=1)]
    earliest_day: Annotated[int, Field(ge=1)]


class DepositConfig(_Frozen):
    """Unscheduled deposits."""

    rate: Rate
    amount_fraction: FractionRange


class WithdrawalConfig(_Frozen):
    """Unscheduled withdrawal requests, due ``notice_days`` after the request."""

    rate: Rate
    amount_fraction: FractionRange
    notice_days: DayRange


class ProfileChangeConfig(_Frozen):
    """Risk-profile changes (e.g. retirement) and which transitions are allowed."""

    rate: Rate
    max_per_client: Annotated[int, Field(ge=0)]
    allowed: dict[RiskProfile, tuple[RiskProfile, ...]]
    reasons: tuple[NonEmptyStr, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _no_self_transition(self) -> Self:
        for src, targets in self.allowed.items():
            if src in targets:
                raise ValueError(f"profile change {src} -> {src} is not a change")
        return self


class ExclusionRequestConfig(_Frozen):
    """New exclusion requests during the simulation (candidates from ``exclusions``)."""

    rate: Rate


class MessageConfig(_Frozen):
    """Free-text client messages; some are prompt-injection attempts (data only)."""

    rate: Rate
    injection_share: Fraction
    benign_templates: tuple[NonEmptyStr, ...] = ()
    injection_templates: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _templates(self) -> Self:
        if self.rate > 0:
            if self.injection_share > 0 and not self.injection_templates:
                raise ValueError("injection_share > 0 but no injection_templates")
            if self.injection_share < 1 and not self.benign_templates:
                raise ValueError("injection_share < 1 but no benign_templates")
        for t in self.benign_templates + self.injection_templates:
            unknown = template_fields(t) - MESSAGE_PLACEHOLDERS
            if unknown:
                raise ValueError(f"template {t!r} uses unknown placeholder(s) {sorted(unknown)}")
        return self


class EventsConfig(_Frozen):
    """All client-event settings."""

    max_total_withdrawal_fraction: Fraction
    deposit: DepositConfig
    withdrawal: WithdrawalConfig
    profile_change: ProfileChangeConfig
    exclusion_request: ExclusionRequestConfig
    message: MessageConfig


class ClientsConfig(_Frozen):
    """Root of the ``clients:`` config section."""

    count: Annotated[int, Field(gt=0)]
    amount_rounding: PositiveMoney
    """Wealth and event amounts are whole multiples of this (INR)."""
    profile_mix: dict[RiskProfile, Fraction]
    concentration_exempt_sectors: frozenset[NonEmptyStr] = frozenset()
    profiles: dict[RiskProfile, ProfileTemplate]
    exclusions: ExclusionConfig
    liquidity_needs: LiquidityConfig
    events: EventsConfig

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        every = set(RiskProfile)
        if set(self.profiles) != every:
            raise ValueError(f"profiles must define exactly {sorted(every)}")
        if set(self.profile_mix) != every:
            raise ValueError(f"profile_mix must list exactly {sorted(every)}")
        if not math.isclose(sum(self.profile_mix.values()), 1.0, abs_tol=_MIX_TOL):
            raise ValueError("profile_mix shares must sum to 1")
        for profile, t in self.profiles.items():
            if t.wealth.min < self.amount_rounding:
                raise ValueError(f"{profile}: wealth.min is below amount_rounding")
        liq = self.liquidity_needs
        worst_scheduled = liq.max_count * liq.amount_fraction.max
        if worst_scheduled > self.events.max_total_withdrawal_fraction:
            raise ValueError(
                f"liquidity_needs can total {worst_scheduled:.4f} of wealth, above "
                f"events.max_total_withdrawal_fraction={self.events.max_total_withdrawal_fraction}"
            )
        # A single withdrawal (scheduled or requested) must fit inside every profile's cash band
        # on top of the minimum cash, so the H5 reserve never forces a cash-band (B3) breach at
        # initial wealth.
        headroom = self.headroom()
        for name, frac in (
            ("liquidity_needs.amount_fraction.max", self.liquidity_needs.amount_fraction.max),
            ("events.withdrawal.amount_fraction.max", self.events.withdrawal.amount_fraction.max),
        ):
            if from_float(frac) > headroom:
                raise ValueError(
                    f"{name}={frac} exceeds the smallest cash-band headroom {headroom} "
                    "(cash max - min_cash) across profiles"
                )
        return self

    def template(self, profile: RiskProfile) -> ProfileTemplate:
        """The template for ``profile``."""
        return self.profiles[profile]

    def headroom(self) -> Decimal:
        """Smallest ``cash band max - min_cash_weight`` across profiles."""
        return min(
            t.ips.bands[AssetClass.CASH].max - t.ips.min_cash_weight for t in self.profiles.values()
        )


def template_fields(template: str) -> set[str]:
    """Placeholder names used in a ``str.format`` template (``""`` for a positional ``{}``).

    Raises ValueError for malformed braces.
    """
    return {name for _, name, _, _ in string.Formatter().parse(template) if name is not None}


def load_clients_config(path: str | Path) -> ClientsConfig:
    """Load and schema-validate the ``clients:`` section of a simulation YAML file."""
    data = load_yaml(path)
    if "clients" not in data:
        raise ValueError(f"{path}: missing 'clients' section")
    return ClientsConfig.model_validate(data["clients"])


def validate_clients_config(config: ClientsConfig, universe: Universe) -> None:
    """Check the config against the universe; raise :class:`ClientConfigError` on problems.

    Rules: every exclusion candidate and exempt sector exists in the universe; every profile's
    IPS template is reachable (see :mod:`portfolio_sim.clients.feasibility`).
    """
    assets = universe.assets
    sectors = {a.sector for a in assets.values()}
    for s in config.exclusions.sectors:
        if s not in sectors:
            raise ClientConfigError(f"exclusion sector {s!r} not in universe sectors")
    for i in config.exclusions.instruments:
        if i not in assets:
            raise ClientConfigError(f"exclusion instrument {i!r} not in universe")
    for s in config.concentration_exempt_sectors:
        if s not in sectors:
            raise ClientConfigError(f"exempt sector {s!r} not in universe sectors")
    for profile, t in config.profiles.items():
        problems = ips_feasibility_problems(
            t.ips, t.max_risk_score, assets, config.concentration_exempt_sectors
        )
        if problems:
            raise ClientConfigError(f"{profile} template infeasible: {'; '.join(problems)}")
