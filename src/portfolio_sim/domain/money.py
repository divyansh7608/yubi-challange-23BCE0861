"""Decimal money helpers with explicit, documented rounding.

All cash amounts in the ledger are ``Decimal`` quantized to the paisa (0.01 INR) using
banker's rounding (ROUND_HALF_EVEN), which is unbiased over many trades. Floats are never
accepted directly for money-like fields: they must be converted explicitly via
:func:`from_float`, so an accidental float can never leak binary rounding error into the ledger.

The quanta below define the currency unit and price tick; they are not tunable policy and
therefore live in code rather than in config YAML.
"""

from __future__ import annotations

import math
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from typing import Annotated, Any

from pydantic import AfterValidator, BeforeValidator
from pydantic_core import PydanticCustomError

PAISA = Decimal("0.01")
PRICE_QUANTUM = Decimal("0.0001")
ROUNDING = ROUND_HALF_EVEN
ZERO = Decimal(0)
ONE = Decimal(1)
BPS_DIVISOR = Decimal(10000)


def from_float(x: float) -> Decimal:
    """Convert a float to Decimal via its shortest repr (``0.1`` -> ``Decimal('0.1')``).

    Raises ValueError for NaN or infinity.
    """
    if not math.isfinite(x):
        raise ValueError(f"cannot convert non-finite float {x!r} to Decimal")
    return Decimal(repr(float(x)))


def _as_decimal(x: Decimal | int | str) -> Decimal:
    """Coerce an int/str/Decimal to a finite Decimal (floats are rejected)."""
    if isinstance(x, float):
        raise TypeError("floats are not accepted for money; use from_float() explicitly")
    try:
        d = x if isinstance(x, Decimal) else Decimal(x)
    except InvalidOperation as exc:
        raise ValueError(f"not a valid decimal: {x!r}") from exc
    if not d.is_finite():
        raise ValueError(f"non-finite decimal: {d!r}")
    return d


def to_money(x: Decimal | int | str) -> Decimal:
    """Quantize an amount to the paisa using ROUND_HALF_EVEN."""
    return _as_decimal(x).quantize(PAISA, rounding=ROUNDING)


def to_price(x: Decimal | int | str) -> Decimal:
    """Quantize a price to 4 decimal places (ROUND_HALF_EVEN); the result must be > 0."""
    p = _as_decimal(x).quantize(PRICE_QUANTUM, rounding=ROUNDING)
    if p <= ZERO:
        raise ValueError(f"price must be positive after rounding, got {p}")
    return p


def bps_cost(notional: Decimal, bps: Decimal | int | str) -> Decimal:
    """Transaction cost of ``bps`` basis points on ``|notional|``, rounded to the paisa."""
    rate = _as_decimal(bps)
    if rate < ZERO:
        raise ValueError("bps must be non-negative")
    return to_money(abs(_as_decimal(notional)) * rate / BPS_DIVISOR)


def safe_ratio(num: Decimal, den: Decimal) -> Decimal:
    """``num / den``, or 0 when ``den`` is 0. Not rounded (full Decimal context precision)."""
    if den == ZERO:
        return ZERO
    return num / den


# --- Pydantic annotated types -------------------------------------------------------------


def _reject_float(v: Any) -> Any:
    # PydanticCustomError (not TypeError) so the failure surfaces as a ValidationError.
    if isinstance(v, float):
        raise PydanticCustomError(
            "float_not_allowed", "floats are not accepted; convert with from_float() first"
        )
    return v


def _finite(v: Decimal) -> Decimal:
    if not v.is_finite():
        raise ValueError("value must be finite")
    return v


def _paisa_exact(v: Decimal) -> Decimal:
    _finite(v)
    if v != v.quantize(PAISA, rounding=ROUNDING):
        raise ValueError(f"money must have at most 2 decimal places, got {v}; use to_money()")
    return v


def _non_negative(v: Decimal) -> Decimal:
    if v < ZERO:
        raise ValueError(f"value must be >= 0, got {v}")
    return v


def _positive(v: Decimal) -> Decimal:
    if v <= ZERO:
        raise ValueError(f"value must be > 0, got {v}")
    return v


def _unit_interval(v: Decimal) -> Decimal:
    _finite(v)
    if not (ZERO <= v <= ONE):
        raise ValueError(f"weight must be in [0, 1], got {v}")
    return v


Money = Annotated[Decimal, BeforeValidator(_reject_float), AfterValidator(_paisa_exact)]
"""Signed paisa-exact amount (e.g. a ledger cash delta)."""

NonNegMoney = Annotated[Money, AfterValidator(_non_negative)]
"""Paisa-exact amount >= 0 (e.g. a transaction cost)."""

PositiveMoney = Annotated[Money, AfterValidator(_positive)]
"""Paisa-exact amount > 0 (e.g. a withdrawal need)."""

Price = Annotated[
    Decimal, BeforeValidator(_reject_float), AfterValidator(_finite), AfterValidator(_positive)
]
"""Finite, strictly positive price."""

Weight = Annotated[Decimal, BeforeValidator(_reject_float), AfterValidator(_unit_interval)]
"""Portfolio weight / fraction in [0, 1]."""

PositiveDecimal = Annotated[
    Decimal, BeforeValidator(_reject_float), AfterValidator(_finite), AfterValidator(_positive)
]
"""Finite Decimal > 0 (e.g. a volatility ceiling)."""
