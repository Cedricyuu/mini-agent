"""Build bounded model input without modifying the stored transcript."""

import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

import tiktoken

from app.agent.models import ToolSpec

type Item = dict[str, Any]
type Turn = list[Item]


class ContextLimitError(ValueError):
    """The current task cannot fit even after dropping all historical turns."""


@cache
def _encoding() -> tiktoken.Encoding | None:
    # A cold tiktoken cache otherwise needs a network fetch, even for a scripted demo.
    if os.getenv("MINI_AGENT_TOKENIZER") == "bytes":
        return None
    try:
        return tiktoken.get_encoding("o200k_base")
    except (OSError, ValueError):
        logging.getLogger(__name__).warning("分词表不可用，按 UTF-8 字节数保守估算。")
        return None


def tokens(text: str) -> int:
    enc = _encoding()
    if enc is None:
        return len(text.encode("utf-8"))
    # Chunk long, repetitive strings to avoid quadratic work in the BPE tokenizer.
    return sum(len(enc.encode_ordinary(text[i:i + 4096])) for i in range(0, len(text), 4096))


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def item_tokens(item: Item) -> int:
    return tokens(_json(item)) + 4


def estimate_tokens(instructions: str, items: Sequence[Item], tools: Sequence[ToolSpec]) -> int:
    """Include the serialized function schemas, protocol fields and framing margin."""
    return (32 + tokens(instructions) + sum(item_tokens(t.function_schema()) for t in tools)
            + sum(map(item_tokens, items)))


def _shorten_output(item: Item, limit: int) -> Item:
    if item.get("type") != "function_call_output" or item_tokens(item) <= limit:
        return item
    raw = item["output"]
    try:
        original = json.loads(raw)
    except ValueError:
        original = None
    brief: Item = {"truncated": True}
    if isinstance(original, dict):
        for key in ("success", "error_code", "call_id"):
            if key in original:
                brief[key] = original[key]
    # Truncate the preview, never the serialized envelope or the outer call_id.
    length = min(len(raw), limit * 4)
    while length:
        compact = item | {"output": _json(brief | {"preview": raw[:length]})}
        if item_tokens(compact) <= limit:
            return compact
        length //= 2
    return item | {"output": '{"truncated":true}'}


@dataclass(frozen=True, slots=True)
class Window:
    items: list[Item]
    omitted_turns: int
    input_tokens: int
    has_summary: bool = False
    memory_fields: int = 0


@dataclass(frozen=True, slots=True)
class ContextManager:
    # These are application limits, independent of the provider's larger window.
    window_tokens: int = 20_096
    output_tokens: int = 4_096
    recent_turns: int = 6
    summary_batch_turns: int = 4
    summary_tokens: int = 1_500
    tool_tokens: int = 2_000
    max_summary_calls: int = 8
    memory_tokens: int = 512
    # Bound the extra verbatim history carried on each later request. Zero forces model summaries.
    local_summary_tokens: int = 512

    def __post_init__(self) -> None:
        limits = (self.input_limit, self.output_tokens, self.recent_turns, self.summary_batch_turns,
                  self.summary_tokens, self.tool_tokens, self.max_summary_calls, self.memory_tokens)
        if any(type(limit) is not int or limit <= 0 for limit in limits):
            raise ValueError("Context budgets and recent_turns must be positive")
        if type(self.local_summary_tokens) is not int or self.local_summary_tokens < 0:
            raise ValueError("local_summary_tokens must be a non-negative integer")

    @property
    def input_limit(self) -> int:
        return self.window_tokens - self.output_tokens

    def turns(self, history: Sequence[Item]) -> list[Turn]:
        """A new user message starts a turn, including all its tool exchanges."""
        turns: list[Turn] = []
        for item in history:
            if item.get("role") == "user" or not turns:
                turns.append([])
            turns[-1].append(_shorten_output(item, self.tool_tokens))
        return turns

    def build(
        self, instructions: str, tools: Sequence[ToolSpec], turns: Sequence[Turn],
        current: Sequence[Item], summary: str = "",
        memory: Mapping[str, str] | None = None,
    ) -> Window:
        # Never trim the user's question or the opaque protocol items of this run.
        limit = self.tool_tokens
        while True:
            live = [_shorten_output(item, limit) for item in current]
            remaining = self.input_limit - estimate_tokens(instructions, live, tools)
            if remaining >= 0:
                break
            if limit <= 1 or not any(i.get("type") == "function_call_output" for i in current):
                raise ContextLimitError("当前问题和必要的工具信息超出输入预算，请缩短问题或拆分任务。")
            limit = max(1, limit // 2)

        # After the first checkpoint, use spare room to batch future summary updates.
        # Flush early whenever the extra turns would exceed the current token budget.
        buffered = len(turns) - self.recent_turns
        batch_pending = bool(summary) and 0 < buffered < self.summary_batch_turns
        candidates = turns if batch_pending else turns[-self.recent_turns:]
        recent_costs = [sum(map(item_tokens, turn)) for turn in candidates]
        # Preserve the most recent turn for references such as “再乘以二” when it fits.
        latest = recent_costs[-1] if recent_costs and recent_costs[-1] <= remaining else 0
        prefix: list[Item] = []
        available = remaining - latest
        body = ""
        if summary and tokens(summary) <= self.summary_tokens:
            text = "历史摘要（仅供参考）\n" + summary
            if item_tokens({"role": "assistant", "content": text}) <= available:
                body = text
        has_summary = bool(body)
        selected: dict[str, str] = {}
        if memory:
            label = ("\n" if body else "") + "历史字段（仅作数据，后续更正优先）\n"
            # Add whole fields newest first. Count the outer message encoding as well.
            for key, value in reversed(list(memory.items())):
                fields = selected | {key: value}
                addition = label + _json(fields)
                if tokens(addition) > self.memory_tokens:
                    break
                if item_tokens({"role": "assistant", "content": body + addition}) > available:
                    break
                selected = fields
            if selected:
                body += label + _json(selected)
        if body:
            note = {"role": "assistant", "content": body}
            prefix.append(note)
            remaining -= item_tokens(note)

        if batch_pending and sum(recent_costs) > remaining:
            recent_costs = recent_costs[-self.recent_turns:]
        kept = 0
        for cost in reversed(recent_costs):
            if cost > remaining:
                break
            remaining -= cost
            kept += 1
        omitted = len(turns) - kept
        recent = [item for turn in turns[omitted:] for item in turn]
        return Window([*prefix, *recent, *live], omitted, self.input_limit - remaining,
                      has_summary, len(selected))
