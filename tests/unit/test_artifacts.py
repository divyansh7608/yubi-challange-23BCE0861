"""Artifact serialisation is canonical: sorted keys, exact Decimals, fixed line endings."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from portfolio_sim.domain import Side
from portfolio_sim.sim.artifacts import dumps, jsonable, write_csv, write_jsonl
from tests.unit.compliance_factories import order


def test_jsonable_handles_models_decimals_sets_paths() -> None:
    o = order("GSEC_5Y", "buy", 3)
    data = jsonable({"o": o, "d": Decimal("1.10"), "s": {"b", "a"}, "p": Path("a") / "b"})
    assert data["o"]["side"] == Side.BUY.value
    assert data["d"] == "1.10"
    assert data["s"] == ["a", "b"]
    assert data["p"] == "a/b"


def test_dumps_is_key_order_independent() -> None:
    assert dumps({"b": 1, "a": [Decimal("0.5")]}) == dumps({"a": [Decimal("0.5")], "b": 1})
    assert dumps({"b": 1, "a": 2}) == '{"a":2,"b":1}'


def test_files_use_lf_line_endings(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "x.jsonl", [{"a": 1}, {"a": 2}])
    write_csv(tmp_path / "x.csv", ["a", "b"], [(Decimal("1.00"), None)])
    assert (tmp_path / "x.jsonl").read_bytes() == b'{"a":1}\n{"a":2}\n'
    assert (tmp_path / "x.csv").read_bytes() == b"a,b\n1.00,\n"
