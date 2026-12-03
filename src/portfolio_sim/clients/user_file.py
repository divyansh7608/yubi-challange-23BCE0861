"""Load user-supplied client profiles (``--clients``) from YAML or CSV.

Each client gives an id, name, risk profile, initial wealth and optionally exclusions, scheduled
liquidity needs and IPS overrides. The IPS starts from the profile's configured template (so the
suitability ceiling ``max_risk_score`` always comes from config, never from the file) and is then
validated with the same Pydantic models and feasibility checks as generated clients:

* schema (unknown fields, bad profile, non-positive wealth, money with > 2 decimals, ...);
* the merged IPS validates (bands contain targets, targets sum to 1, ...) and is reachable
  (:func:`~portfolio_sim.clients.feasibility.ips_feasibility_problems`);
* excluded sectors / instruments exist in the universe; client ids are unique;
* liquidity needs fall inside the horizon ``[1, n_days)``; each fits the client's cash headroom
  (cash band max - min cash) and all of them together stay within
  ``events.max_total_withdrawal_fraction`` of initial wealth (same limits as generated clients).

Every problem in the file is collected and raised together in one :class:`ClientsFileError`.

YAML: a list of mappings, or ``{clients: [...]}``::

    - id: U001
      name: Asha Rao
      risk_profile: conservative
      initial_wealth: 2500000
      excluded_sectors: [TOBACCO]
      liquidity_needs: [{day: 120, amount: 50000, description: school fees}]
      ips_overrides: {max_issuer_weight: 0.08}

CSV columns: ``id, name, risk_profile, initial_wealth`` plus optional ``excluded_sectors``,
``excluded_instruments`` (``;``-separated), ``liquidity_needs`` (``day:amount;day:amount``) and
flat override columns (``max_issuer_weight, max_sector_weight, min_cash_weight,
max_monthly_turnover, max_portfolio_volatility``). Band overrides are YAML-only.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from portfolio_sim.config_io import floats_to_decimal
from portfolio_sim.domain import (
    IPS,
    AllocationBand,
    AssetClass,
    Client,
    LiquidityNeed,
    PositiveMoney,
    RiskProfile,
    from_float,
    to_money,
)
from portfolio_sim.domain.money import ZERO
from portfolio_sim.market.universe import Universe

from .config import ClientsConfig
from .feasibility import ips_feasibility_problems
from .generator import ClientSetup, build_ips

NonEmptyStr = Annotated[str, Field(min_length=1)]
FLAT_OVERRIDES: tuple[str, ...] = (
    "max_issuer_weight", "max_sector_weight", "min_cash_weight", "max_monthly_turnover",
    "max_portfolio_volatility",
)


class ClientsFileError(ValueError):
    """A user clients file has problems; ``problems`` lists every one of them."""

    def __init__(self, path: str | Path, problems: list[str]) -> None:
        self.path = str(path)
        self.problems = list(problems)
        super().__init__(f"{self.path}: {len(problems)} problem(s):\n  - "
                         + "\n  - ".join(problems))


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class NeedSpec(_Frozen):
    """A scheduled withdrawal in the file."""

    day: Annotated[int, Field(ge=1)]
    amount: PositiveMoney
    description: str = "scheduled withdrawal"


class IPSOverrides(_Frozen):
    """Fields of the profile template a client may override."""

    bands: dict[AssetClass, AllocationBand] | None = None
    max_issuer_weight: Decimal | None = None
    max_sector_weight: Decimal | None = None
    min_cash_weight: Decimal | None = None
    max_monthly_turnover: Decimal | None = None
    max_portfolio_volatility: Decimal | None = None


class ClientSpec(_Frozen):
    """One client as written in the file (before IPS construction)."""

    id: NonEmptyStr
    name: NonEmptyStr
    risk_profile: RiskProfile
    initial_wealth: PositiveMoney
    excluded_sectors: frozenset[NonEmptyStr] = frozenset()
    excluded_instruments: frozenset[NonEmptyStr] = frozenset()
    liquidity_needs: tuple[NeedSpec, ...] = ()
    ips_overrides: IPSOverrides | None = None


# --- parsing --------------------------------------------------------------------------------


def _read_yaml(path: Path) -> list[Any]:
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if isinstance(data, dict) and set(data) == {"clients"}:
        data = data["clients"]
    if not isinstance(data, list):
        raise ClientsFileError(path, ["expected a list of clients (or a 'clients:' list)"])
    return data


def _split(cell: str) -> list[str]:
    return [p.strip() for p in cell.split(";") if p.strip()]


def _decimal(text: str) -> Decimal | str:
    try:
        return Decimal(text)
    except InvalidOperation:
        return text  # left for the schema to reject with a clear message


def _csv_row(row: Mapping[str, str | None]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    overrides: dict[str, Any] = {}
    for key, raw in row.items():
        if key is None:
            out["__extra__"] = raw  # more cells than headers
            continue
        cell = (raw or "").strip()
        if not cell:
            continue
        if key in ("excluded_sectors", "excluded_instruments"):
            out[key] = _split(cell)
        elif key == "liquidity_needs":
            needs = []
            for part in _split(cell):
                day, _, amount = part.partition(":")
                needs.append({"day": day.strip(), "amount": _decimal(amount.strip())})
            out[key] = needs
        elif key == "initial_wealth":
            out[key] = _decimal(cell)
        elif key in FLAT_OVERRIDES:
            overrides[key] = _decimal(cell)
        else:
            out[key] = cell
    if overrides:
        out["ips_overrides"] = overrides
    return out


def _read_csv(path: Path) -> list[Any]:
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = {"id", "name", "risk_profile", "initial_wealth"} - set(reader.fieldnames or ())
        if missing:
            raise ClientsFileError(path, [f"CSV header missing column(s): {sorted(missing)}"])
        return [_csv_row(r) for r in reader]


def _errors(exc: ValidationError) -> list[str]:
    return [f"{'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}" for e in exc.errors()]


# --- building and checking one client -------------------------------------------------------


def _build_ips(spec: ClientSpec, config: ClientsConfig) -> IPS:
    template = config.template(spec.risk_profile)
    base = build_ips(
        template,
        excluded_sectors=spec.excluded_sectors,
        excluded_instruments=spec.excluded_instruments,
        liquidity_needs=[LiquidityNeed(day=n.day, amount=n.amount, description=n.description)
                         for n in spec.liquidity_needs],
    )
    if spec.ips_overrides is None:
        return base
    data = base.model_dump()
    for k, v in spec.ips_overrides.model_dump(exclude_none=True).items():
        if k == "bands":
            data["bands"] = {**data["bands"], **v}
        else:
            data[k] = v
    return IPS.model_validate(data)


def _semantic_problems(
    spec: ClientSpec, ips: IPS, config: ClientsConfig, universe: Universe, n_days: int
) -> list[str]:
    assets = universe.assets
    sectors = {a.sector for a in assets.values()}
    p: list[str] = []
    for s in sorted(spec.excluded_sectors - sectors):
        p.append(f"excluded sector {s!r} is not in the universe")
    for i in sorted(spec.excluded_instruments - set(assets)):
        p.append(f"excluded instrument {i!r} is not in the universe")
    template = config.template(spec.risk_profile)
    p += ips_feasibility_problems(ips, template.max_risk_score, assets,
                                  config.concentration_exempt_sectors)
    headroom = ips.bands[AssetClass.CASH].max - ips.min_cash_weight
    total = ZERO
    for n in spec.liquidity_needs:
        if n.day >= n_days:
            p.append(f"liquidity need on day {n.day} is outside the {n_days}-day horizon")
        if n.amount > to_money(headroom * spec.initial_wealth):
            p.append(f"liquidity need of {n.amount} on day {n.day} exceeds the cash headroom "
                     f"{headroom} x initial wealth")
        total += n.amount
    cap = from_float(config.events.max_total_withdrawal_fraction) * spec.initial_wealth
    if total > cap:
        p.append(f"liquidity needs total {total} exceed max_total_withdrawal_fraction x wealth")
    return p


def load_user_clients(
    path: str | Path, config: ClientsConfig, universe: Universe, n_days: int
) -> tuple[ClientSetup, ...]:
    """Validated clients from a YAML or CSV file; raises :class:`ClientsFileError` listing every
    problem. Clients are returned sorted by id."""
    path = Path(path)
    if not path.is_file():
        raise ClientsFileError(path, ["file not found"])
    suffix = path.suffix.lower()
    try:
        if suffix in (".yaml", ".yml"):
            rows = _read_yaml(path)
        elif suffix == ".csv":
            rows = _read_csv(path)
        else:
            raise ClientsFileError(path, [f"unsupported file type {suffix!r} (use .yaml or .csv)"])
    except yaml.YAMLError as exc:
        raise ClientsFileError(path, [f"invalid YAML: {exc}"]) from exc
    if not rows:
        raise ClientsFileError(path, ["no clients in file"])

    problems: list[str] = []
    setups: list[ClientSetup] = []
    seen: dict[str, int] = {}
    for n, raw in enumerate(rows, start=1):
        label = f"client #{n}"
        if isinstance(raw, dict) and raw.get("id"):
            label += f" ({raw['id']})"
        if not isinstance(raw, dict):
            problems.append(f"{label}: expected a mapping, got {type(raw).__name__}")
            continue
        try:
            spec = ClientSpec.model_validate(floats_to_decimal(raw))
        except ValidationError as exc:
            problems += [f"{label}: {e}" for e in _errors(exc)]
            continue
        if spec.id in seen:
            problems.append(f"{label}: duplicate id (also client #{seen[spec.id]})")
        seen.setdefault(spec.id, n)
        try:
            ips = _build_ips(spec, config)
        except ValidationError as exc:
            problems += [f"{label}: IPS: {e}" for e in _errors(exc)]
            continue
        found = _semantic_problems(spec, ips, config, universe, n_days)
        problems += [f"{label}: {m}" for m in found]
        if found:
            continue
        template = config.template(spec.risk_profile)
        client = Client(client_id=spec.id, name=spec.name, risk_profile=spec.risk_profile,
                        max_risk_score=template.max_risk_score, ips=ips)
        setups.append(ClientSetup(client=client, initial_wealth=spec.initial_wealth))
    if problems:
        raise ClientsFileError(path, problems)
    return tuple(sorted(setups, key=lambda s: s.client.client_id))
