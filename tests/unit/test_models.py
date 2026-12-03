"""Validation tests for domain models (valid construction + rejection of bad input)."""

from decimal import Decimal

import pytest
from pydantic import ValidationError

from portfolio_sim.domain import (
    IPS,
    AllocationBand,
    ApprovedOrder,
    Asset,
    AssetClass,
    AssetStatus,
    Client,
    Holding,
    LedgerEntry,
    LedgerEntryType,
    MarketCap,
    Order,
    Portfolio,
    RiskProfile,
    Side,
    Trade,
)
from tests.unit.domain_factories import ips_kwargs, make_assets, make_bands, make_client, make_ips

D = Decimal

# --- Asset --------------------------------------------------------------------------------


def _equity(**over: object) -> Asset:
    base: dict[str, object] = {
        "id": "X", "name": "X", "asset_class": AssetClass.EQUITY, "sector": "IT",
        "issuer": "XCO", "risk_score": 3, "market_cap": MarketCap.LARGE,
        "avg_daily_volume": 1000,
    }
    base.update(over)
    return Asset(**base)  # type: ignore[arg-type]


def test_asset_valid_universe() -> None:
    assets = make_assets()
    assert len(assets) == 5
    assert all(a.is_tradable_for_buy for a in assets.values())


@pytest.mark.parametrize("score", [0, 6, -1])
def test_asset_risk_score_out_of_range(score: int) -> None:
    with pytest.raises(ValidationError):
        _equity(risk_score=score)


def test_bond_requires_rating() -> None:
    with pytest.raises(ValidationError, match="requires a rating"):
        Asset(id="B", name="B", asset_class=AssetClass.CORP_BOND, sector="F", issuer="I",
              risk_score=2, avg_daily_volume=10)


def test_non_bond_rejects_rating() -> None:
    with pytest.raises(ValidationError, match="must not have a rating"):
        _equity(rating="AAA")


def test_equity_requires_market_cap() -> None:
    with pytest.raises(ValidationError, match="requires market_cap"):
        _equity(market_cap=None)


def test_non_equity_rejects_market_cap() -> None:
    with pytest.raises(ValidationError, match="must not have market_cap"):
        Asset(id="G", name="Gold", asset_class=AssetClass.GOLD, sector="GOLD", issuer="G",
              risk_score=3, market_cap=MarketCap.LARGE, avg_daily_volume=10)


@pytest.mark.parametrize("adv", [0, -5])
def test_asset_adv_must_be_positive(adv: int) -> None:
    with pytest.raises(ValidationError):
        _equity(avg_daily_volume=adv)


def test_asset_empty_id_rejected() -> None:
    with pytest.raises(ValidationError):
        _equity(id="  ")


@pytest.mark.parametrize("status", [AssetStatus.SUSPENDED, AssetStatus.DEFAULTED])
def test_suspended_or_defaulted_not_buyable(status: AssetStatus) -> None:
    assert not _equity(status=status).is_tradable_for_buy


def test_extra_field_rejected() -> None:
    with pytest.raises(ValidationError):
        _equity(colour="red")


def test_models_are_frozen() -> None:
    a = _equity()
    with pytest.raises(ValidationError):
        a.risk_score = 1  # type: ignore[misc]


# --- AllocationBand / IPS -----------------------------------------------------------------


def test_band_valid_and_edges() -> None:
    AllocationBand(target=D("0.5"), min=D("0.5"), max=D("0.5"))


@pytest.mark.parametrize(
    ("target", "lo", "hi"),
    [("0.1", "0.2", "0.3"), ("0.4", "0.2", "0.3"), ("0.2", "0.3", "0.1")],
)
def test_band_rejects_target_outside(target: str, lo: str, hi: str) -> None:
    with pytest.raises(ValidationError):
        AllocationBand(target=D(target), min=D(lo), max=D(hi))


def test_band_rejects_float_and_out_of_unit_interval() -> None:
    with pytest.raises(ValidationError):
        AllocationBand(target=0.1, min=D("0"), max=D("0.2"))  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AllocationBand(target=D("1"), min=D("0"), max=D("1.5"))


def test_ips_valid() -> None:
    ips = make_ips()
    assert sum(ips.target_weights().values()) == D("1")


def test_ips_targets_must_sum_to_one() -> None:
    kw = ips_kwargs()
    bands = make_bands()
    bands[AssetClass.GOLD] = AllocationBand(target=D("0.06"), min=D("0"), max=D("0.10"))
    kw["bands"] = bands
    with pytest.raises(ValidationError, match="sum to exactly 1"):
        IPS(**kw)  # type: ignore[arg-type]


def test_ips_missing_asset_class() -> None:
    kw = ips_kwargs()
    bands = make_bands()
    del bands[AssetClass.GOLD]
    kw["bands"] = bands
    with pytest.raises(ValidationError, match="missing asset classes"):
        IPS(**kw)  # type: ignore[arg-type]


def test_ips_min_cash_above_cash_band() -> None:
    kw = ips_kwargs()
    kw["min_cash_weight"] = D("0.25")
    with pytest.raises(ValidationError, match="min_cash_weight"):
        IPS(**kw)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field", ["max_issuer_weight", "max_sector_weight", "max_monthly_turnover"]
)
@pytest.mark.parametrize("value", ["0", "1.2", "-0.1"])
def test_ips_limits_in_open_unit_interval(field: str, value: str) -> None:
    kw = ips_kwargs()
    kw[field] = D(value)
    with pytest.raises(ValidationError):
        IPS(**kw)  # type: ignore[arg-type]


def test_ips_volatility_positive() -> None:
    kw = ips_kwargs()
    kw["max_portfolio_volatility"] = D("0")
    with pytest.raises(ValidationError):
        IPS(**kw)  # type: ignore[arg-type]


def test_ips_reserve_required() -> None:
    ips = make_ips()  # needs: day 30 -> 50k, day 90 -> 20k
    assert ips.reserve_required(day=0, horizon_days=29) == D("0.00")
    assert ips.reserve_required(day=0, horizon_days=30) == D("50000.00")
    assert ips.reserve_required(day=25, horizon_days=100) == D("70000.00")
    assert ips.reserve_required(day=31, horizon_days=10) == D("0.00")
    with pytest.raises(ValueError):
        ips.reserve_required(day=0, horizon_days=-1)


def test_liquidity_need_amount_positive() -> None:
    kw = ips_kwargs()
    kw["liquidity_needs"] = ({"day": 5, "amount": "0"},)
    with pytest.raises(ValidationError):
        IPS(**kw)  # type: ignore[arg-type]


# --- Client -------------------------------------------------------------------------------


def test_client_valid() -> None:
    c = make_client()
    assert c.max_risk_score == 3
    assert "TOBACCO" in c.ips.excluded_sectors


@pytest.mark.parametrize("score", [0, 6])
def test_client_max_risk_score_range(score: int) -> None:
    with pytest.raises(ValidationError):
        Client(client_id="C", name="N", risk_profile=RiskProfile.AGGRESSIVE,
               max_risk_score=score, ips=make_ips())


def test_client_unknown_profile() -> None:
    with pytest.raises(ValidationError):
        Client(client_id="C", name="N", risk_profile="yolo",  # type: ignore[arg-type]
               max_risk_score=3, ips=make_ips())


# --- Holding / Portfolio shape ------------------------------------------------------------


def test_portfolio_key_must_match_instrument() -> None:
    with pytest.raises(ValidationError, match="holdings key"):
        Portfolio(client_id="C", cash=D("0"),
                  holdings={"A": Holding(instrument_id="B", quantity=1)})


def test_portfolio_cash_rejects_float_and_sub_paisa() -> None:
    with pytest.raises(ValidationError):
        Portfolio(client_id="C", cash=100.0)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Portfolio(client_id="C", cash=D("100.001"))


def test_portfolio_can_represent_projected_illegal_state() -> None:
    # Negative cash / quantity is representable so compliance rules H3/H4 can detect it.
    p = Portfolio(client_id="C", cash=D("-10.00"),
                  holdings={"A": Holding(instrument_id="A", quantity=-5)})
    assert p.cash < 0 and p.quantity("A") == -5
    assert p.quantity("MISSING") == 0


# --- Order / ApprovedOrder ----------------------------------------------------------------


def _order(**over: object) -> Order:
    base: dict[str, object] = {
        "order_id": "O1", "client_id": "C001", "instrument_id": "BANK_EQ", "side": Side.BUY,
        "quantity": 10, "decision_day": 5, "source": "pm",
    }
    base.update(over)
    return Order(**base)  # type: ignore[arg-type]


def test_order_valid() -> None:
    o = _order()
    assert o.forced is False


@pytest.mark.parametrize("qty", [0, -1])
def test_order_quantity_positive(qty: int) -> None:
    with pytest.raises(ValidationError):
        _order(quantity=qty)


def test_order_rejects_bad_side_and_negative_day() -> None:
    with pytest.raises(ValidationError):
        _order(side="short")
    with pytest.raises(ValidationError):
        _order(decision_day=-1)


def test_order_rejects_fractional_quantity() -> None:
    with pytest.raises(ValidationError):
        _order(quantity=1.5)


def test_approved_order_valid() -> None:
    ao = ApprovedOrder(order=_order(), approval_id="APP-1", approved_day=5)
    assert ao.order.order_id == "O1"


def test_approved_order_cannot_precede_decision() -> None:
    with pytest.raises(ValidationError, match="precede"):
        ApprovedOrder(order=_order(decision_day=5), approval_id="APP-1", approved_day=4)


def test_approved_order_requires_approval_id() -> None:
    with pytest.raises(ValidationError):
        ApprovedOrder(order=_order(), approval_id="", approved_day=5)


# --- Trade --------------------------------------------------------------------------------


def _trade(**over: object) -> Trade:
    base: dict[str, object] = {
        "trade_id": "T1", "order_id": "O1", "approval_id": "APP-1", "client_id": "C001",
        "instrument_id": "BANK_EQ", "side": Side.BUY, "quantity": 3, "price": D("101.3333"),
        "cost": D("0.30"), "decision_day": 5, "fill_day": 6,
    }
    base.update(over)
    return Trade(**base)  # type: ignore[arg-type]


def test_trade_amounts() -> None:
    buy = _trade()
    assert buy.gross_amount == D("304.00")  # 303.9999 -> 304.00
    assert buy.cash_delta == D("-304.00")
    assert _trade(side=Side.SELL).cash_delta == D("304.00")


@pytest.mark.parametrize("fill_day", [5, 4])
def test_trade_no_look_ahead(fill_day: int) -> None:
    with pytest.raises(ValidationError, match="strictly after"):
        _trade(fill_day=fill_day)


@pytest.mark.parametrize(
    ("field", "value"),
    [("price", D("0")), ("price", 101.5), ("cost", D("-0.01")), ("quantity", 0)],
)
def test_trade_rejects_bad_values(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        _trade(**{field: value})


# --- LedgerEntry --------------------------------------------------------------------------


def _entry(t: LedgerEntryType, cash: str, iid: str | None = None,
           qty: int | None = None) -> LedgerEntry:
    return LedgerEntry(seq=0, day=1, client_id="C001", type=t, cash_delta=D(cash),
                       instrument_id=iid, quantity_delta=qty)


@pytest.mark.parametrize(
    ("t", "cash", "iid", "qty"),
    [
        (LedgerEntryType.DEPOSIT, "100.00", None, None),
        (LedgerEntryType.WITHDRAWAL, "-100.00", None, None),
        (LedgerEntryType.COST, "-0.50", None, None),
        (LedgerEntryType.COST, "0.00", None, None),
        (LedgerEntryType.BUY, "-500.00", "BANK_EQ", 5),
        (LedgerEntryType.SELL, "500.00", "BANK_EQ", -5),
    ],
)
def test_ledger_entry_valid(t: LedgerEntryType, cash: str, iid: str | None,
                            qty: int | None) -> None:
    _entry(t, cash, iid, qty)


@pytest.mark.parametrize(
    ("t", "cash", "iid", "qty"),
    [
        (LedgerEntryType.DEPOSIT, "-100.00", None, None),
        (LedgerEntryType.DEPOSIT, "0.00", None, None),
        (LedgerEntryType.WITHDRAWAL, "100.00", None, None),
        (LedgerEntryType.COST, "0.50", None, None),
        (LedgerEntryType.BUY, "500.00", "BANK_EQ", 5),
        (LedgerEntryType.BUY, "-500.00", "BANK_EQ", -5),
        (LedgerEntryType.SELL, "-500.00", "BANK_EQ", -5),
        (LedgerEntryType.SELL, "500.00", "BANK_EQ", 5),
        (LedgerEntryType.BUY, "-500.00", None, 5),
        (LedgerEntryType.DEPOSIT, "100.00", "BANK_EQ", None),
        (LedgerEntryType.DEPOSIT, "100.005", None, None),
    ],
)
def test_ledger_entry_invalid(t: LedgerEntryType, cash: str, iid: str | None,
                              qty: int | None) -> None:
    with pytest.raises(ValidationError):
        _entry(t, cash, iid, qty)


def test_model_round_trips_through_json() -> None:
    c = make_client()
    assert Client.model_validate_json(c.model_dump_json()) == c
    t = _trade()
    assert Trade.model_validate_json(t.model_dump_json()) == t
