"""DecisionRunner: validation, fallback to the rule-based backend, safe default, logging."""

from __future__ import annotations

import pytest

from portfolio_sim.agents import AnalystRequest, MarketView, RebalanceDecision
from portfolio_sim.backends import DecisionLog, DecisionOutcome, DecisionRunner, InvalidDecision
from portfolio_sim.domain import AssetClass
from tests.unit.agent_factories import StubBackend, make_runner

DAY = 30
VALID = {"day": DAY, "regime": "volatile", "tilts": {"equity": -0.5}, "confidence": 0.5}


def _request(n_returns: int = 5) -> AnalystRequest:
    # n_returns below min_history -> the rule-based answer is the neutral view (easy to recognise)
    return AnalystRequest(day=DAY, n_returns=n_returns, min_history_days=21,
                          long_window_years=0.25, signals={})


def _run(primary: StubBackend, fallback: object = True,
         check: object = None) -> tuple[MarketView, DecisionLog]:
    log = DecisionLog()
    runner = make_runner(primary, fallback=fallback, log=log)  # type: ignore[arg-type]
    return runner.run(_request(), MarketView, check), log  # type: ignore[arg-type]


def test_valid_dict_is_used_and_logged_ok() -> None:
    view, log = _run(StubBackend(VALID))
    assert view.regime == "volatile" and view.tilt(AssetClass.EQUITY) == -0.5
    (rec,) = log.records
    assert (rec.outcome, rec.backend, rec.task, rec.day) == (DecisionOutcome.OK, "stub",
                                                            "market_analyst", DAY)


def test_valid_json_string_is_accepted() -> None:
    view, log = _run(StubBackend(MarketView.model_validate(VALID).model_dump_json()))
    assert view.regime == "volatile"
    assert log.count(DecisionOutcome.OK) == 1


@pytest.mark.parametrize("bad", [
    {**VALID, "tilts": {"equity": 5.0}},           # out of range
    {**VALID, "regime": "panic"},                   # not in the vocabulary
    {**VALID, "confidence": float("nan")},          # non-finite
    {**VALID, "hallucinated_field": 1},             # extra field
    "not json at all",
    None,
    RebalanceDecision(action="hold"),               # wrong model type
])
def test_invalid_output_falls_back_to_rule_based(bad: object) -> None:
    view, log = _run(StubBackend(bad))
    assert view.confidence == 0.0 and view.tilts == {}  # the rule-based neutral view
    (rec,) = log.records
    assert rec.outcome is DecisionOutcome.FALLBACK
    assert rec.backend == "rule_based" and "stub" in rec.detail


def test_backend_exception_falls_back() -> None:
    _, log = _run(StubBackend(TimeoutError("LLM timed out")))
    (rec,) = log.records
    assert rec.outcome is DecisionOutcome.FALLBACK and "TimeoutError" in rec.detail


def test_model_instance_is_revalidated() -> None:
    """A backend returning an unvalidated model instance cannot bypass the schema."""
    forged = MarketView.model_construct(day=DAY, regime="calm", tilts={AssetClass.EQUITY: 9.0},
                                        confidence=1.0, rationale="")
    view, log = _run(StubBackend(forged))
    assert log.count(DecisionOutcome.FALLBACK) == 1
    assert view.tilts == {}


def test_semantic_check_failure_falls_back() -> None:
    def check(v: MarketView) -> None:
        raise InvalidDecision("nope")

    _, log = _run(StubBackend(VALID), check=check)
    # the fallback answer is checked too and also fails -> default
    (rec,) = log.records
    assert rec.outcome is DecisionOutcome.DEFAULT and "InvalidDecision" in rec.detail


def test_both_failing_gives_the_default_response() -> None:
    view, log = _run(StubBackend(RuntimeError("primary")),
                     fallback=StubBackend(RuntimeError("fallback")))
    assert view == _request().default_response()
    (rec,) = log.records
    assert rec.outcome is DecisionOutcome.DEFAULT and rec.backend == "default"
    assert "primary" in rec.detail and "fallback" in rec.detail


def test_no_fallback_gives_default_directly() -> None:
    view, log = _run(StubBackend(RuntimeError("x")), fallback=None)
    assert view == _request().default_response()
    assert log.count(DecisionOutcome.DEFAULT) == 1


def test_fallback_identical_to_primary_is_not_retried() -> None:
    stub = StubBackend(RuntimeError("x"))
    runner = DecisionRunner(stub, DecisionLog(), fallback=stub)
    runner.run(_request(), MarketView)
    assert len(stub.requests) == 1


def test_expected_type_must_match_request() -> None:
    with pytest.raises(TypeError):
        make_runner().run(_request(), RebalanceDecision)


def test_long_error_detail_is_truncated() -> None:
    _, log = _run(StubBackend(RuntimeError("x" * 5000)))
    assert len(log.records[0].detail) < 1100
