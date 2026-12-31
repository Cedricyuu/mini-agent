"""Persist bounded, displayable observations, never raw model responses."""

import json
import re
import sqlite3
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from itertools import islice
from typing import Any


@dataclass(frozen=True, slots=True)
class TraceEvent:
    event_type: str
    step_index: int
    status: str = "completed"
    tool_name: str | None = None
    duration_ms: float | None = None
    details: dict[str, Any] = field(default_factory=dict)


TraceHandler = Callable[[TraceEvent], Awaitable[None]]


async def discard(event: TraceEvent) -> None:
    """Standalone runtime calls don't require a database."""


_PRIVATE = re.compile(
    r"api[_-]?key|password|authorization|bearer|secret|(?:^|[_-])token$|"
    r"(?:access|refresh|auth)[_-]?token|private[_-]?key|cookie|encrypted_content|^reasoning$",
    re.I,
)
_CREDENTIAL = re.compile(
    r"sk-[a-z0-9_-]{6,}|bearer\s+[\w.+/=-]+|"
    r"(?:api[_-]?key|password|secret|(?:access[_-]?)?token)[\"']?\s*[:=]\s*[\"']?[^\s\"'&,;]+",
    re.I,
)


def redact(text: str) -> str:
    return _CREDENTIAL.sub("[redacted]", text[:2048]) + ("…" if len(text) > 2048 else "")


def _details(values: dict[str, Any]) -> str:
    # Bound the entire traversal, including wide and deeply nested tool payloads.
    remaining = 128
    truncated = False

    def clean(value: Any, depth: int = 0) -> Any:
        nonlocal remaining, truncated
        remaining -= 1
        if depth > 7 or remaining < 0:
            truncated = True
            return "…"
        if isinstance(value, str):
            truncated |= len(value) > 2048
            return redact(value)
        if isinstance(value, dict):
            truncated |= len(value) > 24
            return {
                redact(str(k))[:100]: "[redacted]" if _PRIVATE.search(str(k)) else clean(v, depth + 1)
                for k, v in islice(value.items(), 24)
            }
        if isinstance(value, list):
            truncated |= len(value) > 12
            return [clean(item, depth + 1) for item in value[:12]]
        return value

    safe = clean(values)
    if truncated:
        safe["truncated"] = True
    payload = json.dumps(safe, ensure_ascii=False)
    if len(payload) > 8192:
        # Preserve the envelope used by the UI even if a tool returns many large fields.
        compact: dict[str, Any] = {"truncated": True}
        for key in ("arguments", "result"):
            if key in safe:
                value = safe[key]
                compact[key] = {"truncated": True, "preview": json.dumps(value, ensure_ascii=False)[:1600]}
                if key == "result" and isinstance(value, dict):
                    compact[key]["success"] = value.get("success")
        return json.dumps(compact, ensure_ascii=False)
    return payload


def duration_ms(started_at: str, finished_at: str) -> float:
    elapsed = datetime.fromisoformat(finished_at) - datetime.fromisoformat(started_at)
    return round(max(0.0, elapsed.total_seconds() * 1000), 2)


def insert_event(db: sqlite3.Connection, run_id: str, event: TraceEvent, created_at: str) -> None:
    db.execute(
        """INSERT INTO traces (run_id, step_index, event_type, tool_name, status,
                               duration_ms, details, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (run_id, event.step_index, event.event_type, redact(event.tool_name) if event.tool_name else None,
         event.status, event.duration_ms, _details(event.details), created_at),
    )
