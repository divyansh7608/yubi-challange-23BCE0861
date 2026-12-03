"""Tests for Decimal money helpers and annotated money types."""

from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ValidationError

from portfolio_sim.domain.money import (
    Money,
    NonNegMoney,
    Price,
    Weight,
    bps_cost,
    from_float,
    safe_ratio,
    to_money,
    to_price,
)


class _M(BaseModel):
    m: Money


class _NN(BaseModel):
    m: NonNegMoney


class _P(BaseModel):
    p: Price


class _W(BaseModel):
    w: Weight


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.005", "1.00"),  # half-even: round to even paisa
        ("1.015", "1.02"),
        ("1.025", "1.02"),
        ("-1.005", "-1.00"),
        ("2", "2.00"),
    ],
)
def test_to_money_rounds_half_even(raw: str, expected: str) -> None:
    assert to_money(Decimal(raw)) == Decimal(expected)


def test_to_money_rejects_float() -> None:
    with pytest.raises(TypeError):
        to_money(0.1)  # type: ignore[arg-type]


def test_from_float_uses_shortest_repr() -> None:
    assert from_float(0.1) == Decimal("0.1")
    binary = 0.1
    assert Decimal(binary) != Decimal("0.1")  # why from_float exists


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_from_float_rejects_non_finite(bad: float) -> None:
    with pytest.raises(ValueError):
        from_float(bad)


def test_to_money_rejects_nan_decimal() -> None:
    with pytest.raises(ValueError):
        to_money(Decimal("NaN"))


def test_to_price() -> None:
    assert to_price(Decimal("101.123456")) == Decimal("101.1235")
    with pytest.raises(ValueError):
        to_price(Decimal("0.00001"))
    with pytest.raises(ValueError):
        to_price(Decimal(-5))


def test_bps_cost() -> None:
    assert bps_cost(Decimal(100000), 10) == Decimal("100.00")
    assert bps_cost(Decimal(-100000), Decimal("2.5")) == Decimal("25.00")
    with pytest.raises(ValueError):
        bps_cost(Decimal(100), -1)


def test_safe_ratio() -> None:
    assert safe_ratio(Decimal(1), Decimal(4)) == Decimal("0.25")
    assert safe_ratio(Decimal(1), Decimal(0)) == Decimal(0)


def test_money_type_accepts_decimal_int_str() -> None:
    assert _M(m=Decimal("1.50")).m == Decimal("1.50")
    assert _M(m=3).m == Decimal(3)
    assert _M(m="-7.25").m == Decimal("-7.25")


@pytest.mark.parametrize("bad", [1.5, "1.001", "NaN", "Infinity", "abc"])
def test_money_type_rejects(bad: object) -> None:
    with pytest.raises(ValidationError):
        _M(m=bad)


def test_non_neg_money_rejects_negative() -> None:
    with pytest.raises(ValidationError):
        _NN(m=Decimal("-0.01"))


@pytest.mark.parametrize("bad", [0, "-1", 1.0, "NaN"])
def test_price_rejects(bad: object) -> None:
    with pytest.raises(ValidationError):
        _P(p=bad)


@pytest.mark.parametrize("bad", ["-0.01", "1.01", 0.5])
def test_weight_rejects(bad: object) -> None:
    with pytest.raises(ValidationError):
        _W(w=bad)


_decimals = st.decimals(
    min_value=Decimal("-1e12"), max_value=Decimal("1e12"), allow_nan=False, allow_infinity=False
)


@given(_decimals)
def test_to_money_idempotent(x: Decimal) -> None:
    once = to_money(x)
    assert to_money(once) == once


@given(_decimals)
def test_to_money_error_at_most_half_paisa(x: Decimal) -> None:
    assert abs(to_money(x) - x) <= Decimal("0.005")


@given(st.floats(allow_nan=False, allow_infinity=False, min_value=-1e12, max_value=1e12))
def test_from_float_round_trips(x: float) -> None:
    assert float(from_float(x)) == x
