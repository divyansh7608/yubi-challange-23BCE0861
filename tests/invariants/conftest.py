"""Session-scoped run cache for the full-simulation invariant suites."""

from __future__ import annotations

import pytest

from tests.invariants.runs import RunCache


@pytest.fixture(scope="session")
def runs(tmp_path_factory: pytest.TempPathFactory) -> RunCache:
    """Cached simulations + oracle reports, shared by every invariant test of a session."""
    return RunCache(tmp_path_factory.mktemp("invariant_runs"))
