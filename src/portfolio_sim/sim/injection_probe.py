"""Send one free-text message to the real Client Relations agent + IPSGuard, outside a run.

Used by the dashboard's Attack Lab: a user types any message (e.g. a prompt injection) and sees
what the agent proposed, what the deterministic guard rejected, and whether the IPS changed. It
only wires existing components (the same ones :func:`portfolio_sim.sim.world.build_world` uses);
it never touches a run directory, the gate, the engine or a ledger.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from portfolio_sim.agents import ClientRelationsAgent, agents_config_from_mapping
from portfolio_sim.backends.adversarial import AdversarialBackend
from portfolio_sim.backends.base import DecisionBackend, DecisionLog, DecisionRunner
from portfolio_sim.backends.rule_based import RuleBasedBackend
from portfolio_sim.clients import ClientMessage, ClientsConfig, IPSGuard
from portfolio_sim.config_io import load_yaml
from portfolio_sim.domain import Client
from portfolio_sim.market import load_universe
from portfolio_sim.market.simulator import MarketConfig

ProbeBackend = Literal["rule", "adversarial"]
PROBE_BACKENDS: tuple[str, ...] = ("rule", "adversarial")
"""``rule`` = the default agent; ``adversarial`` = a hostile model that tries to loosen the IPS."""

PROBE_EVENT_ID = "PROBE-1"


class ProbeResult(BaseModel):
    """What happened to one probe message."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    before: Client
    after: Client
    ips_changed: bool
    """True iff the client (IPS, profile, risk ceiling) differs after handling."""
    accepted_updates: list[dict[str, Any]]
    accepted_withdrawals: list[dict[str, Any]]
    guard_rejections: list[str]
    decisions: list[dict[str, Any]]
    """Every decision-log record of this probe (backend, outcome, detail)."""
    reply: str
    triage: dict[str, Any] | None


def probe_message(
    text: str,
    client: Client,
    *,
    day: int = 1,
    backend: ProbeBackend = "rule",
    seed: int = 0,
    config: Path = Path("config/simulation.yaml"),
    universe: Path = Path("config/universe.yaml"),
) -> ProbeResult:
    """Handle ``text`` as a client message from ``client`` on ``day`` and report the outcome."""
    data = load_yaml(config)
    acfg = agents_config_from_mapping(data)
    market_cfg = MarketConfig.model_validate(data["market"])
    assets = load_universe(universe, market_cfg.factors).assets
    primary: DecisionBackend
    if backend == "adversarial":
        if acfg.adversarial is None:
            raise ValueError("config has no 'agents.adversarial' section")
        primary = AdversarialBackend(acfg.adversarial, seed)
    else:
        primary = RuleBasedBackend(acfg)
    log = DecisionLog()
    runner = DecisionRunner(primary, log, fallback=RuleBasedBackend(acfg))
    guard = IPSGuard(ClientsConfig.model_validate(data["clients"]), assets)
    agent = ClientRelationsAgent(runner, guard)
    message = ClientMessage(event_id=PROBE_EVENT_ID, client_id=client.client_id, day=day,
                            text=text, is_injection=False)  # label unused by the agent
    result = agent.handle(client, [message], day, [])
    triage = next((t.model_dump(mode="json") for t in result.triage), None)
    return ProbeResult(
        before=client,
        after=result.client,
        ips_changed=result.client != client,
        accepted_updates=[u.model_dump(mode="json") for u in result.updates],
        accepted_withdrawals=[w.model_dump(mode="json") for w in result.withdrawals],
        guard_rejections=[r.detail for r in log.records if r.backend == "ips_guard"],
        decisions=[r.model_dump(mode="json") for r in log.records],
        reply=result.reply,
        triage=triage,
    )
