"""Tiny YAML loading helpers shared by every config loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from portfolio_sim.domain.money import from_float


def floats_to_decimal(obj: Any) -> Any:
    """Return a copy of ``obj`` with every float (in nested dicts/lists) converted via
    :func:`~portfolio_sim.domain.money.from_float` (``0.15`` -> ``Decimal('0.15')``).

    YAML parses ``0.15`` as a float, but Decimal model fields (weights, money) reject floats on
    purpose; this is the single explicit, exact conversion point for config values.
    Booleans and ints are left unchanged.
    """
    if isinstance(obj, float):
        return from_float(obj)
    if isinstance(obj, dict):
        return {k: floats_to_decimal(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return type(obj)(floats_to_decimal(v) for v in obj)
    return obj


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file with ``safe_load`` and require a mapping at the top level.

    Raises TypeError if the document is empty or not a mapping.
    """
    with Path(path).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a YAML mapping at the top level")
    return data
