"""Detect consecutive tool calls that make no progress within one run."""

import json
from hashlib import blake2s
from typing import Any

from app.agent.models import ToolCall


class LoopGuard:
    def __init__(self, max_repeats: int = 3) -> None:
        if type(max_repeats) is not int or max_repeats < 2:
            raise ValueError("max_repeats must be an integer of at least 2")
        self.max_repeats = max_repeats
        self._last: bytes | None = None
        self._count = 0

    def observe(self, call: ToolCall, result: dict[str, Any]) -> bool:
        """Return True once the same action and observation reach the limit."""
        # Ignore transport metadata only at the top level, never inside tool data.
        observation = {k: v for k, v in result.items() if k not in ("call_id", "duration_ms")}
        payload = json.dumps([call.name, call.arguments, observation], sort_keys=True)
        fingerprint = blake2s(payload.encode()).digest()
        self._count = self._count + 1 if fingerprint == self._last else 1
        self._last = fingerprint
        return self._count >= self.max_repeats
