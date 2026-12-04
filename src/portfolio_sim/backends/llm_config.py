"""LLM settings: call budget / limits from ``llm:`` in simulation.yaml, endpoint from env vars.

The endpoint is configured **only** through environment variables (never in a config file, so no
key can be committed): ``LLM_BASE_URL``, ``LLM_API_KEY``, ``LLM_MODEL``. The defaults point at a
local Ollama, which needs no real key.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_API_KEY = "ollama"
DEFAULT_MODEL = "qwen2.5:7b"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LLMConfig(_Frozen):
    """``llm:`` section of the simulation config."""

    llm_clients: Annotated[int, Field(ge=0)]
    """Portfolio Manager reviews use the LLM for the first N client ids (sorted)."""
    llm_days: Annotated[int, Field(ge=0)]
    """Portfolio Manager and Market Analyst use the LLM on decision days < N."""
    max_calls: Annotated[int, Field(ge=0)]
    """Cap on LLM calls (attempts, repairs included) per run."""
    timeout_seconds: Annotated[float, Field(gt=0)]
    max_output_tokens: Annotated[int, Field(ge=16)]
    fallback_warn_rate: Annotated[float, Field(ge=0, le=1)]
    """Report a quality warning when an agent's fallback rate exceeds this."""


def llm_config_from_mapping(data: dict[str, Any]) -> LLMConfig:
    """Build the LLM config from a parsed simulation.yaml mapping."""
    if "llm" not in data:
        raise ValueError("simulation config missing 'llm' section (needed by llm / replay)")
    return LLMConfig.model_validate(data["llm"])


class LLMEndpoint(_Frozen):
    """An OpenAI-compatible chat endpoint."""

    base_url: str = DEFAULT_BASE_URL
    api_key: str = Field(default=DEFAULT_API_KEY, repr=False)
    model: str = DEFAULT_MODEL

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> LLMEndpoint:
        """Endpoint from ``LLM_*`` environment variables (empty or unset = default)."""
        env = os.environ if environ is None else environ
        return cls(
            base_url=env.get("LLM_BASE_URL") or DEFAULT_BASE_URL,
            api_key=env.get("LLM_API_KEY") or DEFAULT_API_KEY,
            model=env.get("LLM_MODEL") or DEFAULT_MODEL,
        )
