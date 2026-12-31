"""Shared contract for model-visible arguments and trusted execution context."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Supplied by the host for one run, never populated from model arguments."""

    user_id: str
    session_id: str
    request_id: str
    now: datetime = field(default_factory=lambda: datetime.now().astimezone())

    def __post_init__(self) -> None:
        if not all(key.strip() for key in (self.user_id, self.session_id, self.request_id)):
            raise ValueError("User, session and request IDs must be non-empty")
        if self.now.utcoffset() is None:
            raise ValueError("ToolContext.now must be timezone-aware")


class ToolError(Exception):
    """An expected error with a message safe to return to the model."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class Tool[Args: ToolArgs](ABC):
    name: str
    description: str
    args_model: type[Args]
    timeout_seconds: float = 8.0
    side_effect: bool = False

    @abstractmethod
    async def execute(self, args: Args, context: ToolContext) -> dict[str, Any]:
        """Execute with validated arguments and return JSON-serializable data."""
