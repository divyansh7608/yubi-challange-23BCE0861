"""Architecture test: agents, backends and the Risk Officer cannot reach the gate or execution.

Static (AST) scan of every module in those packages. Agents only *propose*; the only way to an
ApprovedOrder is ComplianceGate.review, called by the orchestrator (Phase 8). The scan also checks
that no module in these packages ever writes ``forced=True``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "portfolio_sim"
SCANNED = sorted(
    p for pkg in ("agents", "backends", "risk") for p in (SRC / pkg).rglob("*.py")
)
FORBIDDEN_MODULES = (
    "portfolio_sim.compliance.gate",
    "portfolio_sim.compliance.monitor",
    "portfolio_sim.compliance.corrective",
    "portfolio_sim.execution",
    "portfolio_sim.orchestrator",
)
FORBIDDEN_NAMES = {
    "ComplianceGate", "ComplianceMonitor", "corrective_orders", "ApprovedOrder",
    "ExecutionEngine", "Ledger",
}


def _imports(path: Path) -> list[tuple[str, str | None]]:
    """``(module, imported name or None)`` for every import in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[tuple[str, str | None]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend((a.name, None) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:  # relative import inside portfolio_sim.<pkg>
                pkg = path.relative_to(SRC).parts[0]
                mod = f"portfolio_sim.{pkg}.{mod}" if mod else f"portfolio_sim.{pkg}"
            out.extend((mod, a.name) for a in node.names)
    return out


def test_scan_covers_the_packages() -> None:
    names = {p.name for p in SCANNED}
    assert {"analyst.py", "client_relations.py", "portfolio_manager.py", "base.py",
            "rule_based.py", "risk_officer.py"} <= names


@pytest.mark.parametrize("path", SCANNED, ids=lambda p: str(p.relative_to(SRC)))
def test_no_path_to_gate_or_execution(path: Path) -> None:
    for module, name in _imports(path):
        assert not module.startswith(FORBIDDEN_MODULES), f"{path.name} imports {module}"
        assert name not in FORBIDDEN_NAMES, f"{path.name} imports {name} from {module}"


@pytest.mark.parametrize("path", SCANNED, ids=lambda p: str(p.relative_to(SRC)))
def test_never_creates_forced_orders(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "forced":
            assert isinstance(node.value, ast.Constant) and node.value.value is False, (
                f"{path.name}:{node.lineno} sets forced to something other than False")
