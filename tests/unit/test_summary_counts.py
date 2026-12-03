"""Run-summary gate counts: H7 (firm-wide liquidity) is capacity-limited, not a rule violation."""

from __future__ import annotations

from typing import Any

from portfolio_sim.sim.summary import CAPACITY_RULES, gate_counts


def _v(rule: str) -> dict[str, str]:
    return {"rule_id": rule, "key": "k", "reason": "r"}


def _decision(forced: bool, rejected: list[list[str]], repaired: list[list[str]],
              approved: int = 1) -> dict[str, Any]:
    return {
        "forced": forced,
        "approved": [{}] * approved,
        "rejected": [{"violations": [_v(r) for r in rules]} for rules in rejected],
        "repaired": [{"violations": [_v(r) for r in rules]} for rules in repaired],
    }


def test_h7_is_the_only_capacity_rule() -> None:
    assert CAPACITY_RULES == frozenset({"H7"})


def test_h7_only_rejection_is_capacity_limited_not_blocked() -> None:
    c = gate_counts([_decision(False, [["H7"], ["H7", "H7"]], [])], forced=False)
    assert c.blocked == {} and c.capacity_rejected == 2 and c.rejected == 2


def test_mixed_rejection_counts_under_its_violated_rules_only() -> None:
    c = gate_counts([_decision(False, [["H7", "B3"], ["B1", "B3"]], [])], forced=False)
    assert c.blocked == {"B1": 1, "B3": 2}
    assert c.capacity_rejected == 0


def test_repairs_clipped_by_h7_are_capacity_limited() -> None:
    c = gate_counts([_decision(True, [], [["H7"], ["B4"], ["H3", "H7"]])], forced=True)
    assert c.capacity_repaired == 2 and c.repaired == 3


def test_forced_and_agent_decisions_are_counted_separately() -> None:
    decisions = [_decision(False, [["H7"]], [], approved=2), _decision(True, [["B3"]], [])]
    agent, forced = gate_counts(decisions, False), gate_counts(decisions, True)
    assert (agent.approved, agent.capacity_rejected, agent.blocked) == (2, 1, {})
    assert (forced.approved, forced.capacity_rejected, forced.blocked) == (1, 0, {"B3": 1})
