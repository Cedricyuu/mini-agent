"""Turn a complete model response into exactly one runtime decision."""

import json
import math
from typing import Any

from app.agent.models import FinalAnswer, ModelResponse, ToolCall


class InvalidModelOutput(ValueError):
    """The response cannot safely be interpreted as an answer or a tool call."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def _arguments(raw: object) -> dict[str, Any]:
    if not isinstance(raw, str):
        raise InvalidModelOutput("Expected JSON-encoded tool arguments")
    try:
        result = json.loads(
            raw,
            object_pairs_hook=_unique_object,
            parse_constant=_finite_float,
            parse_float=_finite_float,
        )
    except (ValueError, RecursionError):
        raise InvalidModelOutput("Invalid tool arguments") from None
    if not isinstance(result, dict):
        raise InvalidModelOutput("Tool arguments must be a JSON object")
    return result


def _items(value: Any) -> list[dict[str, Any]] | tuple[dict[str, Any], ...]:
    if not isinstance(value, (list, tuple)) or not all(isinstance(i, dict) for i in value):
        raise InvalidModelOutput("Expected a sequence of output items")
    return value


def _string(item: dict[str, Any], key: str) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise InvalidModelOutput(f"Missing or invalid {key}")
    return value


def parse_output(response: ModelResponse) -> FinalAnswer | ToolCall:
    if response.status != "completed":
        raise InvalidModelOutput("Model response did not complete")

    summaries: list[str] = []
    texts: list[str] = []
    refusals: list[str] = []
    call = None
    for item in _items(response.output):
        if item.get("status") not in (None, "completed"):
            raise InvalidModelOutput("Incomplete output item")
        kind = item.get("type")
        if kind == "reasoning":
            for part in _items(item.get("summary", [])):
                if part.get("type") == "summary_text":
                    summaries.append(_string(part, "text"))
        elif kind == "function_call":
            if call is not None:
                raise InvalidModelOutput("Multiple tool calls are not supported")
            call = item
        elif kind == "message":
            if item.get("role", "assistant") != "assistant":
                raise InvalidModelOutput("Unexpected message role")
            for part in _items(item.get("content")):
                if part.get("type") == "refusal":
                    refusals.append(_string(part, "refusal"))
                elif part.get("type") == "output_text":
                    if item.get("phase") != "commentary":
                        text = part.get("text")
                        if not isinstance(text, str):
                            raise InvalidModelOutput("Invalid output text")
                        texts.append(text)
                else:
                    raise InvalidModelOutput("Unsupported message content")
        else:
            raise InvalidModelOutput("Unsupported output item")

    summary = "\n".join(summaries) or None
    if refusals:
        if call is not None:
            raise InvalidModelOutput("Conflicting refusal and tool call")
        return FinalAnswer(text="\n".join(refusals), reasoning_summary=summary, is_refusal=True)
    if call is not None:
        return ToolCall(
            name=_string(call, "name"),
            arguments=_arguments(call.get("arguments")),
            call_id=_string(call, "call_id"),
            reasoning_summary=summary,
        )
    answer = "".join(texts)
    if answer.strip():
        return FinalAnswer(text=answer, reasoning_summary=summary)
    raise InvalidModelOutput("No final answer or tool call")
