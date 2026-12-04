"""Read one run directory (``reports/runs/<run_id>/``). The reporting package's only input."""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path
from typing import Any

import pandas as pd


class RunData:
    """Lazy, read-only access to the artifacts of one run."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        if not (self.run_dir / "settings.json").is_file():
            raise FileNotFoundError(f"{self.run_dir}: not a run directory (no settings.json)")

    def _json(self, name: str) -> dict[str, Any]:
        return json.loads((self.run_dir / name).read_text(encoding="utf-8"))

    def _jsonl(self, name: str) -> list[dict[str, Any]]:
        with (self.run_dir / name).open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def _csv(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.run_dir / name)

    @cached_property
    def settings(self) -> dict[str, Any]:
        """The run's resolved settings (``settings.json``)."""
        return self._json("settings.json")

    @cached_property
    def summary(self) -> dict[str, Any]:
        """The run's own counters (``metrics.json``)."""
        return self._json("metrics.json")["summary"]

    @cached_property
    def daily(self) -> pd.DataFrame:
        """Value, cash and asset-class weights per client per day."""
        return self._csv("daily_values.csv")

    @cached_property
    def ledger(self) -> pd.DataFrame:
        """The append-only ledger."""
        return self._csv("ledger.csv")

    @cached_property
    def trades(self) -> pd.DataFrame:
        """Every fill."""
        return self._csv("trades.csv")

    @cached_property
    def passive_breaches(self) -> list[dict[str, Any]]:
        """Every passive breach with open / cure day and recorded reasons."""
        return self._jsonl("passive_breaches.jsonl")

    @cached_property
    def deviations(self) -> list[dict[str, Any]]:
        """Permitted deviations (IPS precedence)."""
        return self._jsonl("permitted_deviations.jsonl")

    @cached_property
    def client_events(self) -> list[dict[str, Any]]:
        """Client events and how each was handled (``client_messages.jsonl``)."""
        return self._jsonl("client_messages.jsonl")

    @cached_property
    def client_history(self) -> list[dict[str, Any]]:
        """Each client's state on day 0 and after every accepted IPS change."""
        return self._jsonl("client_history.jsonl")

    @cached_property
    def agent_decisions(self) -> list[dict[str, Any]]:
        """Every agent decision record (backend, outcome, detail)."""
        return self._jsonl("agent_decisions.jsonl")
