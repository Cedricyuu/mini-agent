"""Lossless compaction of completed dialogue for summarization only."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.agent.context import Turn, item_tokens, tokens


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


# Compare the entire line including spaces, punctuation and any other numbers.
_NUMBERED = re.compile(r"([^0-9]*)([0-9]{1,18})(?![0-9])(.*)")
_MIN_RUN = 5


def _pack_lines(text: str) -> tuple[str | dict, int]:
    """A list of literal blocks and runs joined with LF reconstructs the exact text."""
    if text.count("\n") < _MIN_RUN - 1:
        return text, 0
    lines = text.split("\n")
    blocks: list[str | dict] = []
    start = i = folded = 0
    while i + _MIN_RUN <= len(lines):
        line = lines[i]
        end = i + 1
        if lines[end] == line:
            while end < len(lines) and lines[end] == line:
                end += 1
            run = {"重复行": line, "行数": end - i}
        elif match := _NUMBERED.fullmatch(line):
            prefix, digits, suffix = match.groups()
            first = int(digits)
            while end < len(lines):
                number = str(first + end - i).zfill(len(digits))
                if lines[end] != prefix + number + suffix:
                    break
                end += 1
            last = str(first + end - i - 1).zfill(len(digits))
            run = {"前缀": prefix, "连续编号": [digits, last], "后缀": suffix, "行数": end - i}
        else:
            i += 1
            continue
        if end - i < _MIN_RUN:
            i += 1
            continue
        if start < i:
            blocks.append("\n".join(lines[start:i]))
        blocks.append(run)
        folded += end - i
        start = i = end
    if not folded:
        return text, 0
    if start < len(lines):
        blocks.append("\n".join(lines[start:]))
    return {"逐行": blocks}, folded


@dataclass(frozen=True, slots=True)
class PackedTurn:
    items: Turn
    text: str
    cost: int
    folded_lines: int


def pack_turn(turn: Turn) -> PackedTurn:
    """Never transform protocol items, tool payloads, or the source transcript."""
    def measure(items: Turn, lines: int) -> PackedTurn:
        text = _json(items)
        cost = item_tokens({"role": "user", "content": "历史轮次\n" + text})
        return PackedTurn(items, text, cost, lines)

    original = measure(turn, 0)
    folded = 0
    packed = []
    for item in turn:
        if item.get("role") in ("user", "assistant") and isinstance(item.get("content"), str):
            value, count = _pack_lines(item["content"])
            if count:
                item = item | {"content": value}
                folded += count
        packed.append(item)
    if not folded:
        return original
    candidate = measure(packed, folded)
    return candidate if candidate.cost < original.cost else original


def local_note(previous: str, turns: Sequence[PackedTurn], limit: int) -> str | None:
    """Append short verbatim question/answer records. Tool exchanges need a model."""
    if not limit or not turns:
        return None
    lines = [previous] if previous else []
    for turn in turns:
        if len(turn.items) != 2:
            return None
        question, answer = turn.items
        if (question.get("role") != "user" or answer.get("role") != "assistant"
                or set(question) != {"role", "content"} or set(answer) != {"role", "content"}):
            return None
        lines.append(_json({"用户": question["content"], "助手": answer["content"]}))
    text = "\n".join(lines)
    return text if tokens(text) <= limit else None
