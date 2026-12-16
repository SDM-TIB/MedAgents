"""Unified trace format shared by all harnesses.

One JSON Lines file per question: ``runs/<run_id>/traces/<question_id>.jsonl``.
Every line is one event with the envelope::

    {"v": 1, "seq": 12, "ts": "2026-12-13T20:31:02.123456+00:00", "t_s": 4.218,
     "run_id": "...", "question_id": "...", "source": "tools", "type": "tool_call", ...}

``source`` says who observed the event:

* ``loop``    the orchestrating harness loop (authoritative for timing, limits, final result)
* ``tools``   the shared tool service (authoritative for every tool call, result and budget)
* ``adapter`` the native harness, normalised from its own event stream

Event types and their payload fields:

==================  ============================================================
run_start           stage, model, harness, images, skills_mode, audience, budget,
                    tools, skills (name, sha256), prompt_sha256
prompt              text, text_sha256, images [{path, sha256, width, height}]
harness_start       argv (secrets never appear in argv), pid
model_message       text, phase (when the harness reports one)
reasoning           reported (boolean only, no private text stored)
native_tool_call    name, arguments, status, call_id; what the harness itself
                    reported. ``foreign: true`` marks a tool outside the shared set.
tool_call           call_id, name, arguments
tool_result         call_id, name, status (ok|error|refused), duration_s,
                    text, text_sha256, images [{sha256, width, height, kind}],
                    plus tool specific fields (page_ids, exit_code, ...)
budget              kind (search|wall_clock), used, limit, exhausted
skill_loaded        skill, file, sha256, via, call_id
usage               input_tokens, output_tokens, ... (token counts only)
error               where, message
abort               reason (wall_clock|harness_exit|signal), detail
harness_end         exit_code, duration_s
final               status, decision, answer, evidence, gap, parse_status,
                    skill_self_report, skills_loaded
run_end             status, duration_s
==================  ============================================================

The trace carries no monetary information. :func:`scrub` removes every key
that looks like a price or cost from data taken over from native harnesses or
provider responses before it is written.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

TRACE_VERSION = 1

EVENT_TYPES = frozenset({
    "run_start", "prompt", "harness_start", "model_message", "reasoning",
    "native_tool_call", "tool_call", "tool_result", "budget", "skill_loaded",
    "usage", "error", "abort", "harness_end", "final", "run_end",
})

# Keys removed from anything that enters a trace, manifest or response file.
_COST_KEY = re.compile(r"cost|price|pricing|usd|billing|billed|credit|spend|dollar", re.IGNORECASE)
# Keys whose values must never be written, whatever their origin.
_SECRET_KEY = re.compile(r"api[_-]?key|authorization|secret|password|access[_-]?token|refresh[_-]?token|id[_-]?token|bearer", re.IGNORECASE)


def scrub(value: Any) -> Any:
    """Return a copy of ``value`` without cost-like or secret-like keys."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if isinstance(key, str) and (_COST_KEY.search(key) or _SECRET_KEY.search(key)):
                continue
            out[key] = scrub(item)
        return out
    if isinstance(value, (list, tuple)):
        return [scrub(item) for item in value]
    return value


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


class Tracer:
    """Append-only, thread-safe writer of one question trace."""

    def __init__(self, path: str | os.PathLike, run_id: str, question_id: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            raise FileExistsError(f"trace already exists, refusing to overwrite: {self.path}")
        self.run_id = run_id
        self.question_id = question_id
        self._lock = threading.Lock()
        self._seq = 0
        self._t0 = time.monotonic()
        self._handle = open(self.path, "x", encoding="utf-8")

    def elapsed(self) -> float:
        return time.monotonic() - self._t0

    def emit(self, source: str, type: str, **fields: Any) -> dict:
        if type not in EVENT_TYPES:
            raise ValueError(f"unknown trace event type: {type}")
        if source not in ("loop", "tools", "adapter"):
            raise ValueError(f"unknown trace source: {source}")
        with self._lock:
            event = {
                "v": TRACE_VERSION,
                "seq": self._seq,
                "ts": utc_now(),
                "t_s": round(self.elapsed(), 3),
                "run_id": self.run_id,
                "question_id": self.question_id,
                "source": source,
                "type": type,
            }
            event.update({"reported": True} if type == "reasoning" else scrub(fields))
            self._seq += 1
            self._handle.write(json.dumps(event, ensure_ascii=False) + "\n")
            self._handle.flush()
            return event

    def close(self) -> None:
        with self._lock:
            if not self._handle.closed:
                self._handle.flush()
                os.fsync(self._handle.fileno())
                self._handle.close()


def read_trace(path: str | os.PathLike) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
