"""How a chat call reaches a model: one small interface, so HTTP, recording and replay swap freely.

A :class:`Transport` returns a :class:`ChatReply` or raises :class:`TransportError`. The backend
(prompting, validation, repair, budget) is identical whatever the transport is.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from portfolio_sim.backends.llm_config import LLMEndpoint

TIMEOUT = "timeout"
UNREACHABLE = "unreachable"
HTTP_ERROR = "http_error"
CACHE_MISS = "cache_miss"

Message = dict[str, str]


@dataclass(frozen=True)
class ChatCall:
    """One chat request. ``(key, attempt)`` identifies it in a replay file."""

    key: str
    attempt: int
    task: str
    model: str
    messages: tuple[Message, ...]
    max_tokens: int


@dataclass(frozen=True)
class ChatReply:
    """The model's text plus what the call cost."""

    text: str
    latency_ms: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached: bool = False
    """Served from a record file (no model was called)."""


class TransportError(Exception):
    """The call produced no model text (``kind``: timeout / unreachable / http_error /
    cache_miss)."""

    def __init__(self, kind: str, detail: str, latency_ms: int = 0) -> None:
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail
        self.latency_ms = latency_ms


class Transport(Protocol):
    """Anything that can answer a :class:`ChatCall`."""

    def send(self, call: ChatCall) -> ChatReply:
        """The reply, or :class:`TransportError`."""
        ...


class HttpTransport:
    """``POST {base_url}/chat/completions`` on any OpenAI-compatible server (default Ollama)."""

    def __init__(
        self,
        endpoint: LLMEndpoint,
        timeout_seconds: float,
        client: httpx.Client | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._client = client or httpx.Client(timeout=timeout_seconds)

    def send(self, call: ChatCall) -> ChatReply:
        """Call the model at temperature 0, asking for a JSON object."""
        url = self._endpoint.base_url.rstrip("/") + "/chat/completions"
        body = {
            "model": call.model,
            "messages": list(call.messages),
            "temperature": 0,
            "max_tokens": call.max_tokens,
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {self._endpoint.api_key}"}
        started = time.perf_counter()

        def elapsed() -> int:
            return round((time.perf_counter() - started) * 1000)

        try:
            response = self._client.post(url, json=body, headers=headers)
        except httpx.ConnectTimeout as exc:
            raise TransportError(UNREACHABLE, f"{url}: {exc}", elapsed()) from exc
        except httpx.TimeoutException as exc:
            raise TransportError(TIMEOUT, f"{url}: {exc}", elapsed()) from exc
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise TransportError(UNREACHABLE, f"{url}: {exc}", elapsed()) from exc
        if response.status_code != 200:
            raise TransportError(
                HTTP_ERROR, f"status {response.status_code}: {response.text[:200]}", elapsed())
        try:
            data = response.json()
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
            if not isinstance(text, str):
                raise TypeError("content is not a string")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise TransportError(HTTP_ERROR, f"unexpected response body: {exc}", elapsed()) from exc
        return ChatReply(text=text, latency_ms=elapsed(),
                         prompt_tokens=usage.get("prompt_tokens"),
                         completion_tokens=usage.get("completion_tokens"))
