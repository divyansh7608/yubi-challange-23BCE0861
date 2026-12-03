"""Collect per-run records in memory and write them as deterministic files.

Everything written to ``reports/runs/<run_id>/`` is a pure function of the run's inputs: rows are
emitted in simulation order (which is itself deterministic), JSON keys are sorted, Decimals are
written as exact strings, and nothing time- or machine-dependent (timestamps, runtimes, absolute
output paths) is included. Runtime goes only to ``reports/summary.json``.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel

ARTIFACT_FILES: tuple[str, ...] = (
    "settings.json",
    "daily_values.csv",
    "analyst_views.jsonl",
    "proposals.jsonl",
    "gate_decisions.jsonl",
    "trades.csv",
    "ledger.csv",
    "execution_events.jsonl",
    "passive_breaches.jsonl",
    "permitted_deviations.jsonl",
    "client_messages.jsonl",
    "withdrawals.jsonl",
    "client_history.jsonl",
    "agent_decisions.jsonl",
    "llm_calls.jsonl",
    "metrics.json",
)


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


def write_json(path: Path, obj: Any) -> None:
    """Pretty, canonical JSON file with a trailing newline."""
    path.write_text(dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_jsonl(path: Path, rows: Iterable[Any]) -> None:
    """One canonical JSON object per line."""
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(dumps(r) + "\n")


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    """CSV with ``\\n`` line endings; Decimals/ints/strs written as ``str``."""
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else str(v) for v in r])


@dataclass
class Recorder:
    """In-memory rows collected by the orchestrator during the daily loop."""

    analyst_views: list[dict[str, Any]] = field(default_factory=list)
    proposals: list[dict[str, Any]] = field(default_factory=list)
    gate_decisions: list[dict[str, Any]] = field(default_factory=list)
    client_events: list[dict[str, Any]] = field(default_factory=list)
    withdrawals: list[dict[str, Any]] = field(default_factory=list)
    daily_values: list[tuple[Any, ...]] = field(default_factory=list)
    breach_detections: int = 0
    """Client-days with at least one passive breach detected."""
    submit_rejections: int = 0
    """Approvals the engine refused at submit time (should be 0: would indicate a bug)."""
