from collections.abc import Sequence
from typing import Any, Protocol

from app.agent.models import ModelResponse, ToolSpec


class ModelError(Exception):
    """A model request failed. Only transient failures may be retried."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class LLMAdapter(Protocol):
    async def generate(
        self,
        *,
        instructions: str,
        items: Sequence[dict[str, Any]],
        tools: Sequence[ToolSpec],
    ) -> ModelResponse:
        """Make one request. Return ordered Responses-style items for the parser."""
        ...
