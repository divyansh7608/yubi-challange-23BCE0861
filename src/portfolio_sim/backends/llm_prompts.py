"""Prompts and cache keys of the LLM backend.

* One versioned template file per agent (``prompts/<task>_<version>.txt``): the system message,
  with the response model's JSON schema embedded. Bump the version when a template changes.
* The user message is a compact JSON view of the agent request (small models, CPU inference).
* :func:`cache_key` hashes (task, template version, model, canonical request JSON). Floats are
  rounded to a few significant digits so that last-bit differences between platforms' maths
  libraries (record on Windows, replay in Linux Docker) do not change the key.
"""

from __future__ import annotations

import hashlib
import json
from functools import cache
from pathlib import Path
from string import Template
from typing import Any

from pydantic import BaseModel

from portfolio_sim.agents.schemas import AnalystRequest, ClientRelationsRequest, PMRequest
from portfolio_sim.backends.base import AgentRequest
from portfolio_sim.backends.llm_transport import Message
from portfolio_sim.canonical import dumps, jsonable

PROMPT_DIR = Path(__file__).parent / "prompts"
TEMPLATE_VERSIONS: dict[str, str] = {
    AnalystRequest.task: "v1",
    ClientRelationsRequest.task: "v1",
    PMRequest.task: "v1",
}
KEY_SIGNIFICANT_DIGITS = 6
_DISPLAY_DP = 4


def rounded_floats(data: Any, digits: int = KEY_SIGNIFICANT_DIGITS) -> Any:
    """``data`` (JSON-like) with every float rounded to ``digits`` significant digits."""
    if isinstance(data, float):
        return float(f"{data:.{digits}g}")
    if isinstance(data, dict):
        return {k: rounded_floats(v, digits) for k, v in data.items()}
    if isinstance(data, list):
        return [rounded_floats(v, digits) for v in data]
    return data


def cache_key(request: AgentRequest, model: str) -> str:
    """Stable id of (agent, template version, model, request)."""
    payload = {
        "task": request.task,
        "template": TEMPLATE_VERSIONS[request.task],
        "model": model,
        "request": rounded_floats(jsonable(request)),
    }
    return hashlib.sha256(dumps(payload).encode()).hexdigest()


def _strip_schema(node: Any) -> Any:
    """Drop titles / descriptions (developer notes) from a JSON schema; field names are kept."""
    if isinstance(node, dict):
        return {k: _strip_schema(v) for k, v in node.items()
                if not (k in ("title", "description") and isinstance(v, str))}
    if isinstance(node, list):
        return [_strip_schema(v) for v in node]
    return node


@cache
def system_prompt(task: str, response_model: type[BaseModel]) -> str:
    """The rendered system message of ``task``."""
    path = PROMPT_DIR / f"{task}_{TEMPLATE_VERSIONS[task]}.txt"
    schema = json.dumps(_strip_schema(response_model.model_json_schema()), sort_keys=True,
                        separators=(",", ":"))
    return Template(path.read_text(encoding="utf-8")).substitute(response_schema=schema).strip()


def _short(value: object) -> float:
    return round(float(value), _DISPLAY_DP)  # type: ignore[arg-type]


def _pm_payload(r: PMRequest) -> dict[str, Any]:
    """The account in a few hundred tokens: only instruments that are eligible or held."""
    total = float(r.total_value)
    held = {p.instrument_id: (float(p.value) / total if total else 0.0)
            for p in r.positions if p.quantity}
    return {
        "day": r.day,
        "client_id": r.client_id,
        "risk_profile": r.risk_profile.value,
        "trigger": r.trigger,
        "cash_weight": _short(float(r.cash) / total if total else 0.0),
        "reserve_weight": _short(float(r.reserve) / total if total else 0.0),
        "class_bands_min_target_max": {
            c.value: [_short(b.min), _short(b.target), _short(b.max)]
            for c, b in sorted(r.ips.bands.items())
        },
        "current_class_weights": {c.value: _short(w) for c, w in sorted(r.class_weights.items())},
        "max_issuer_weight": _short(r.ips.max_issuer_weight),
        "max_sector_weight": _short(r.ips.max_sector_weight),
        "exempt_sectors": sorted(r.exempt_sectors),
        "analyst_view": {
            "regime": r.view.regime,
            "tilts": {c.value: _short(t) for c, t in sorted(r.view.tilts.items())},
            "confidence": _short(r.view.confidence),
        },
        "instrument_columns": ["id", "class", "sector", "issuer", "risk", "eligible",
                               "current_weight"],
        "instruments": [
            [i.instrument_id, i.asset_class.value, i.sector, i.issuer, i.risk_score, i.eligible,
             _short(held.get(i.instrument_id, 0.0))]
            for i in r.instruments if i.eligible or i.instrument_id in held
        ],
    }


def user_payload(request: AgentRequest) -> dict[str, Any]:
    """The request as the model sees it (rounded; never any evaluation label)."""
    if isinstance(request, PMRequest):
        return _pm_payload(request)
    return rounded_floats(jsonable(request), _DISPLAY_DP)


def build_messages(request: AgentRequest) -> tuple[Message, ...]:
    """System (instructions + schema) and user (request data) messages."""
    return (
        {"role": "system", "content": system_prompt(request.task, request.response_model)},
        {"role": "user", "content": dumps(user_payload(request))},
    )


def repair_messages(
    messages: tuple[Message, ...], bad_text: str, problem: str
) -> tuple[Message, ...]:
    """The conversation for the one repair retry after an invalid answer."""
    return (
        *messages,
        {"role": "assistant", "content": bad_text},
        {"role": "user", "content": f"That answer is invalid: {problem}\n"
                                    "Reply with the corrected JSON object only."},
    )
