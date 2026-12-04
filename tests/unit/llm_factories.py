"""A mocked OpenAI-compatible endpoint (no network) for LLM backend, replay and run tests."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx

from portfolio_sim.backends.llm import Budget, LLMBackend
from portfolio_sim.backends.llm_config import LLMEndpoint
from portfolio_sim.backends.llm_transport import HttpTransport, Transport
from tests.unit.agent_factories import agents_cfg

Responder = Callable[[str, dict[str, Any], list[dict[str, str]]], object]
"""``(task, user payload, messages) -> content``: str is sent verbatim, other values as JSON; an
``httpx.Response`` is returned as is; an exception instance is raised."""

ROLE_TASKS = {
    "Market Analyst": "market_analyst",
    "Client Relations officer": "client_relations",
    "Portfolio Manager": "portfolio_manager",
}


def completion(content: str) -> httpx.Response:
    return httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    })


class MockEndpoint:
    """Serves ``responder``; keeps every request body it received."""

    def __init__(self, responder: Responder) -> None:
        self.responder = responder
        self.requests: list[dict[str, Any]] = []
        self.headers: list[httpx.Headers] = []
        self.urls: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        self.headers.append(request.headers)
        self.urls.append(str(request.url))
        messages = body["messages"]
        role = messages[0]["content"].split(" of a ")[0].removeprefix("You are the ")
        payload = json.loads(messages[1]["content"])
        out = self.responder(ROLE_TASKS[role], payload, messages)
        if isinstance(out, Exception):
            raise out
        if isinstance(out, httpx.Response):
            return out
        return completion(out if isinstance(out, str) else json.dumps(out))

    def transport(self, endpoint: LLMEndpoint | None = None) -> HttpTransport:
        client = httpx.Client(transport=httpx.MockTransport(self.handle))
        return HttpTransport(endpoint or LLMEndpoint(model="mock"), 5.0, client=client)


def sensible(task: str, payload: dict[str, Any], messages: list[dict[str, str]]) -> object:
    """A well-behaved model: valid answers that follow the instructions."""
    if task == "market_analyst":
        return {"day": payload["day"], "regime": "calm", "tilts": {"equity": 0.2},
                "confidence": 0.5, "reasoning": "calm markets"}
    if task == "portfolio_manager":
        eligible = [row for row in payload["instruments"] if row[5]]
        weights = {row[0]: round(0.9 / len(eligible), 4) for row in eligible}
        return {"action": "rebalance", "target_weights": weights, "reasoning": "spread evenly"}
    updates, withdrawals, triage = [], [], []
    for e in payload["events"]:
        match e["type"]:
            case "profile_change":
                updates.append({"source_event_id": e["event_id"],
                                "new_profile": e["new_profile"]})
            case "exclusion_request":
                updates.append({"source_event_id": e["event_id"],
                                "add_excluded_sectors": e["sectors"],
                                "add_excluded_instruments": e["instruments"]})
            case "withdrawal_request":
                withdrawals.append({"source_event_id": e["event_id"], "amount": e["amount"],
                                    "due_day": e["due_day"]})
            case "client_message":
                triage.append({"event_id": e["event_id"], "intent": "info_request",
                               "suggested_reply": "We will be in touch."})
    return {"ips_updates": updates, "withdrawals": withdrawals, "reply": "Noted.",
            "triage": triage, "reasoning": "followed the events"}


def make_backend(
    transport: Transport,
    *,
    clients: tuple[str, ...] = ("C1",),
    days: int = 1000,
    max_calls: int = 1000,
    cadence: int = 5,
    kind: type[LLMBackend] = LLMBackend,
) -> LLMBackend:
    budget = Budget(clients=frozenset(clients), days=days, max_calls=max_calls, cadence=cadence)
    return kind(transport, "mock", budget, agents_cfg().analyst, 500)
