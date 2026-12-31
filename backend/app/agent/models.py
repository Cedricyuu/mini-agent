"""Data passed between the runtime, output parser and model adapters."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]

    def function_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "strict": True,
        }


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
        )


@dataclass(frozen=True, slots=True)
class ModelResponse:
    # Keep the original ordered items for continuation, including opaque provider data.
    output: tuple[dict[str, Any], ...]
    status: str = "completed"
    usage: TokenUsage = TokenUsage()


@dataclass(frozen=True, slots=True)
class FinalAnswer:
    text: str
    reasoning_summary: str | None = None
    is_refusal: bool = False


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    call_id: str
    reasoning_summary: str | None = None


class RunStatus(StrEnum):
    COMPLETED = "completed"
    TOOL_REQUESTED = "tool_requested"
    MAX_STEPS_REACHED = "max_steps_reached"
    TIMEOUT = "timeout"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    LOOP_DETECTED = "loop_detected"
    CONTEXT_LIMIT = "context_limit"


@dataclass(frozen=True, slots=True)
class RunResult:
    status: RunStatus
    step_count: int
    usage: TokenUsage
    decision: FinalAnswer | ToolCall | None = None
    error: str | None = None
