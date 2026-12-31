from collections.abc import Iterable, Sequence
from copy import deepcopy
from typing import Any

from app.agent.models import ModelResponse, ToolSpec
from app.llm.base import ModelError


class MockLLMAdapter:
    """Replay a script of responses or errors, recording each input for assertions."""

    def __init__(self, script: Iterable[ModelResponse | ModelError]) -> None:
        self._script = iter(script)
        self.requests: list[dict[str, Any]] = []

    async def generate(
        self,
        *,
        instructions: str,
        items: Sequence[dict[str, Any]],
        tools: Sequence[ToolSpec],
    ) -> ModelResponse:
        self.requests.append(
            {"instructions": instructions, "items": deepcopy(list(items)), "tools": deepcopy(list(tools))}
        )
        response = next(self._script, None)
        if response is None:
            raise ModelError("Mock response script exhausted")
        if isinstance(response, ModelError):
            raise response
        return response
