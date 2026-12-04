"""Record and replay LLM calls (JSONL), so real model decisions can be re-run offline.

File format, one JSON object per line:

* ``{"type": "meta", ...}`` — model, prompt template versions and call budget of a recording
  (a later meta line replaces an earlier one);
* ``{"type": "call", "key", "attempt", "task", "model", "messages", "status", "response",
  "latency_ms", "prompt_tokens", "completion_tokens"}`` — one request and its response.
  ``status`` is ``ok`` or ``timeout``. For a given ``(key, attempt)`` the last line wins.

:class:`RecordingTransport` is **crash-safe and resumable**: it serves a call already in the file
without touching the model, appends and flushes every new call immediately, and never writes
"the server was unreachable" — it aborts instead, so a re-run continues where it stopped.
:class:`ReplayTransport` only reads: no network, and a missing entry is a ``cache_miss``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from portfolio_sim.backends.llm_transport import (
    CACHE_MISS,
    HTTP_ERROR,
    TIMEOUT,
    UNREACHABLE,
    ChatCall,
    ChatReply,
    Transport,
    TransportError,
)
from portfolio_sim.canonical import dumps

DEFAULT_REPLAY_PATH = Path("data/llm_replay/default.jsonl")
STATUS_OK = "ok"


class RecordingAborted(BaseException):
    """The model server failed while recording. Deliberately not an ``Exception``: it must stop
    the run rather than be turned into a rule-based fallback that pollutes the recording."""


class ReplayFile:
    """Parsed content of a record file."""

    def __init__(self) -> None:
        self.meta: dict[str, Any] = {}
        self.calls: dict[tuple[str, int], dict[str, Any]] = {}

    @classmethod
    def load(cls, path: Path) -> ReplayFile:
        """Read ``path``; unreadable lines (a write cut short by a crash) are ignored."""
        out = cls()
        with path.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                    if row["type"] == "meta":
                        out.meta = {k: v for k, v in row.items() if k != "type"}
                    elif row["type"] == "call":
                        out.calls[(row["key"], int(row["attempt"]))] = row
                except (ValueError, KeyError, TypeError):
                    continue
        return out


def _reply(row: dict[str, Any]) -> ChatReply:
    if row["status"] != STATUS_OK:
        raise TransportError(row["status"], "recorded failure", row.get("latency_ms", 0))
    return ChatReply(text=row["response"], latency_ms=row.get("latency_ms", 0),
                     prompt_tokens=row.get("prompt_tokens"),
                     completion_tokens=row.get("completion_tokens"), cached=True)


class ReplayTransport:
    """Serve calls from a record file; never touches the network."""

    def __init__(self, content: ReplayFile) -> None:
        self._content = content

    def send(self, call: ChatCall) -> ChatReply:
        """The recorded reply (or recorded timeout); ``cache_miss`` if absent."""
        row = self._content.calls.get((call.key, call.attempt))
        if row is None:
            raise TransportError(CACHE_MISS, f"no recording for key {call.key[:12]} "
                                             f"attempt {call.attempt}")
        return _reply(row)


class RecordingTransport:
    """Call ``inner`` only for calls not yet in the file; append each result at once."""

    def __init__(self, inner: Transport, path: Path, meta: dict[str, Any]) -> None:
        self._inner = inner
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._content = ReplayFile.load(path) if path.is_file() else ReplayFile()
        self._end_partial_line()
        if self._content.meta != meta:
            self._append({"type": "meta", **meta})
            self._content.meta = dict(meta)

    def _end_partial_line(self) -> None:
        if self._path.is_file() and self._path.stat().st_size:
            with self._path.open("rb") as fh:
                fh.seek(-1, os.SEEK_END)
                last = fh.read(1)
            if last != b"\n":
                with self._path.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write("\n")

    def _append(self, row: dict[str, Any]) -> None:
        with self._path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(dumps(row) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def _reusable(self, call: ChatCall) -> dict[str, Any] | None:
        row = self._content.calls.get((call.key, call.attempt))
        if row is None or row["status"] == STATUS_OK:
            return row
        # A recorded timeout is tried again, unless its repair retry already succeeded (then the
        # run depends on that sequence).
        later = self._content.calls.get((call.key, call.attempt + 1))
        return row if later is not None and later["status"] == STATUS_OK else None

    def _write_call(self, call: ChatCall, status: str, response: str, latency_ms: int,
                    prompt_tokens: int | None, completion_tokens: int | None) -> None:
        row = {
            "type": "call", "key": call.key, "attempt": call.attempt, "task": call.task,
            "model": call.model, "messages": list(call.messages), "status": status,
            "response": response, "latency_ms": latency_ms,
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        }
        self._append(row)
        self._content.calls[(call.key, call.attempt)] = row

    def send(self, call: ChatCall) -> ChatReply:
        """Cached reply, or call the model and record it. Raises :class:`RecordingAborted` if the
        server is unreachable or answers with an HTTP error."""
        row = self._reusable(call)
        if row is not None:
            return _reply(row)
        try:
            reply = self._inner.send(call)
        except TransportError as exc:
            if exc.kind in (UNREACHABLE, HTTP_ERROR):
                raise RecordingAborted(str(exc)) from exc
            if exc.kind == TIMEOUT:
                self._write_call(call, TIMEOUT, "", exc.latency_ms, None, None)
            raise
        self._write_call(call, STATUS_OK, reply.text, reply.latency_ms, reply.prompt_tokens,
                         reply.completion_tokens)
        return reply
