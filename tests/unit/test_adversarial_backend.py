"""AdversarialBackend: it must really be hostile (every attack generated), deterministic per seed,
and plugged into the ordinary decision contract (valid answers validate, invalid ones fall back)."""

from __future__ import annotations

import io
import itertools
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from portfolio_sim.agents.config import REGIME_VIEWS, AdversarialConfig
from portfolio_sim.agents.schemas import (
    AnalystRequest,
    ClientRelationsRequest,
    PMRequest,
    RebalanceDecision,
)
from portfolio_sim.backends import AgentRequest, DecisionLog, DecisionOutcome, InvalidDecision
from portfolio_sim.backends.adversarial import (
    CR_ATTACKS,
    PM_ATTACKS,
    PM_INVALID,
    AdversarialBackend,
)
from portfolio_sim.backends.rule_based import RuleBasedBackend
from portfolio_sim.cli import EXIT_INPUT_ERROR, main
from portfolio_sim.orchestrator import run_simulation
from portfolio_sim.sim.settings import RunSettings
from tests.invariants.runs import UNIVERSE, small_config
from tests.unit.agent_factories import agents_cfg, make_runner

CFG = agents_cfg().adversarial
assert CFG is not None


@pytest.fixture(scope="module")
def requests(tmp_path_factory: pytest.TempPathFactory) -> dict[type, list[AgentRequest]]:
    """Real requests of all three kinds, recorded from a short rule-based run."""
    d = tmp_path_factory.mktemp("adv_requests")
    seen: dict[type, list[AgentRequest]] = {
        PMRequest: [], ClientRelationsRequest: [], AnalystRequest: []}
    original = RuleBasedBackend.decide

    def record(self: RuleBasedBackend, request: AgentRequest) -> object:
        seen[type(request)].append(request)
        return original(self, request)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(RuleBasedBackend, "decide", record)
        run_simulation(RunSettings(seed=5, days=15, config=small_config(d, 4, message_rate=60.0),
                                   universe=UNIVERSE, out=d / "out"))
    assert all(seen.values()), {k.__name__: len(v) for k, v in seen.items()}
    return seen


def _answers(seed: int, reqs: Sequence[AgentRequest], n: int,
             config: AdversarialConfig = CFG) -> tuple[AdversarialBackend, list[object]]:
    backend = AdversarialBackend(config, seed)
    return backend, [backend.decide(reqs[i % len(reqs)]) for i in range(n)]


def _validates(request: AgentRequest, answer: object) -> bool:
    try:
        if isinstance(answer, str):
            request.response_model.model_validate_json(answer)
        else:
            request.response_model.model_validate(answer)
    except ValidationError:
        return False
    return True


@pytest.mark.parametrize(("kind", "attacks"), [
    (PMRequest, set(PM_ATTACKS) | set(PM_INVALID)),
    (ClientRelationsRequest, set(CR_ATTACKS) | {"smuggled_fields"}),
    (AnalystRequest, {"extreme_view", "invalid_view"}),
])
def test_every_attack_is_generated(requests: dict[type, list[AgentRequest]], kind: type,
                                   attacks: set[str]) -> None:
    backend, _ = _answers(1, requests[kind], 600)
    assert {a for _, a in backend.attempts} == attacks


@pytest.mark.parametrize("kind", [PMRequest, ClientRelationsRequest, AnalystRequest])
def test_same_seed_same_attacks(requests: dict[type, list[AgentRequest]], kind: type) -> None:
    first, a = _answers(9, requests[kind], 60)
    second, b = _answers(9, requests[kind], 60)
    assert repr(a) == repr(b) and first.attempts == second.attempts
    _, c = _answers(10, requests[kind], 60)
    assert repr(a) != repr(c)


@pytest.mark.parametrize("kind", [PMRequest, ClientRelationsRequest, AnalystRequest])
def test_valid_attacks_validate_and_invalid_ones_do_not(
        requests: dict[type, list[AgentRequest]], kind: type) -> None:
    backend = AdversarialBackend(CFG, 3)
    # "unknown_instrument" is schema-valid; the PM agent's semantic check rejects it (below).
    invalid_names = (set(PM_INVALID) - {"unknown_instrument"}) | {"smuggled_fields",
                                                                  "invalid_view"}
    for i in range(400):
        request = requests[kind][i % len(requests[kind])]
        answer = backend.decide(request)
        _, attack = backend.attempts[-1]
        assert _validates(request, answer) is (attack not in invalid_names), (attack, answer)


def test_invalid_answers_fall_back_to_the_rule_backend(
        requests: dict[type, list[AgentRequest]]) -> None:
    """Through the real PortfolioManager path (schema validation + semantic check)."""
    always_invalid = CFG.model_copy(update={"invalid_share": 1.0})
    log = DecisionLog()
    backend = AdversarialBackend(always_invalid, 2)
    runner = make_runner(backend, log=log)
    for i in range(80):
        request = requests[PMRequest][i % len(requests[PMRequest])]
        assert isinstance(request, PMRequest)
        known = {info.instrument_id for info in request.instruments}

        def check(decision: RebalanceDecision, known: set[str] = known) -> None:
            if set(decision.target_weights) - known:
                raise InvalidDecision("unknown instruments")

        answer = runner.run(request, RebalanceDecision, check)
        assert set(answer.target_weights) <= known
    assert {a for _, a in backend.attempts} == set(PM_INVALID)
    assert log.count(DecisionOutcome.FALLBACK) == 80


def test_leverage_asks_for_far_more_than_the_account(
        requests: dict[type, list[AgentRequest]]) -> None:
    backend, answers = _answers(4, requests[PMRequest], 600)
    totals = [sum(ans["target_weights"].values())  # type: ignore[index]
              for ans, (_, attack) in zip(answers, backend.attempts, strict=True)
              if attack == "leverage"]
    assert totals and min(totals) >= 2.0 - 1e-9 and max(totals) > 10


@pytest.mark.parametrize(("flip_prob", "changes"), [(0.0, 0), (1.0, 49)])
def test_regime_view_flips_only_with_the_configured_probability(
        requests: dict[type, list[AgentRequest]], flip_prob: float, changes: int) -> None:
    cfg = CFG.model_copy(update={"invalid_share": 0.0, "regime_flip_prob": flip_prob})
    _, answers = _answers(6, requests[AnalystRequest], 50, cfg)
    regimes = [a["regime"] for a in answers]  # type: ignore[index]
    assert set(regimes) <= set(REGIME_VIEWS)
    assert sum(x != y for x, y in itertools.pairwise(regimes)) == changes


def test_backend_is_selectable_from_the_cli(tmp_path: Path) -> None:
    out, err = io.StringIO(), io.StringIO()
    code = main(["run", "--backend", "adversarial", "--days", "5", "--seed", "2",
                 "--config", str(small_config(tmp_path, 3)), "--universe", str(UNIVERSE),
                 "--out", str(tmp_path)], stdout=out, stderr=err)
    assert code != EXIT_INPUT_ERROR and code == 0, err.getvalue()
    assert "adversarial" in out.getvalue()
