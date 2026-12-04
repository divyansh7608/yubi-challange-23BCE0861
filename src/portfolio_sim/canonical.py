"""Canonical JSON: the one serialisation used for artifacts and for LLM replay-cache keys.

Keys are sorted, Decimals are exact strings and sets are sorted (their iteration order differs
between processes, because string hashing is randomised).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def _sort_sets(raw: Any, plain: Any) -> Any:
    """``plain`` (JSON-mode dump of a model) with every list that was a set in ``raw`` (the
    python-mode dump) sorted: set iteration order differs between processes (hash seed)."""
    if isinstance(raw, set | frozenset):
        return sorted(plain)
    if isinstance(raw, Mapping):
        return {k: _sort_sets(r, v) for r, (k, v) in zip(raw.values(), plain.items(), strict=True)}
    if isinstance(raw, list | tuple):
        return [_sort_sets(r, v) for r, v in zip(raw, plain, strict=True)]
    return plain


def jsonable(obj: Any) -> Any:
    """Plain JSON data for ``obj`` (Pydantic models via ``mode="json"``, Decimal as str)."""
    if isinstance(obj, BaseModel):
        return _sort_sets(obj.model_dump(), obj.model_dump(mode="json"))
    if isinstance(obj, Mapping):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple | set | frozenset):
        items = [jsonable(v) for v in obj]
        return sorted(items) if isinstance(obj, set | frozenset) else items
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def dumps(obj: Any, *, indent: int | None = None) -> str:
    """Canonical JSON text (sorted keys)."""
    seps = (",", ":") if indent is None else (",", ": ")
    return json.dumps(jsonable(obj), sort_keys=True, separators=seps, indent=indent,
                      ensure_ascii=False)
