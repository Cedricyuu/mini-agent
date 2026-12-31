import asyncio
import json
from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from app.agent import context
from app.agent.context import ContextManager, estimate_tokens, item_tokens, tokens
from app.agent.models import ModelResponse, RunStatus, ToolSpec
from app.agent.runtime import AgentRuntime
from app.llm.mock_client import MockLLMAdapter

TOOL = ToolSpec("query", "查询", {"type": "object", "properties": {}, "required": []})
QUESTION = {"role": "user", "content": "查询"}
CALL = {"type": "function_call", "call_id": "one", "name": "query", "arguments": "{}"}
REPLY = {"role": "assistant", "content": "已经查到。"}
FINAL = ModelResponse(({"type": "message", "content": [{"type": "output_text", "text": "结束"}]},))


def test_input_budget_includes_instructions_schemas_and_output_reservation():
    cost = estimate_tokens("规则", [QUESTION], [TOOL])
    assert cost > estimate_tokens("规则", [QUESTION], []) > estimate_tokens("", [QUESTION], [])
    assert cost == estimate_tokens("规则", [QUESTION], []) + item_tokens(TOOL.function_schema())
    for extra in [0, 1]:
        model = MockLLMAdapter([FINAL])
        limits = ContextManager(window_tokens=cost + 50, output_tokens=50 + extra)
        runtime = AgentRuntime(model, instructions="规则", context=limits)
        result = asyncio.run(runtime.run(QUESTION["content"], tools=[TOOL]))
        assert result.status == (RunStatus.CONTEXT_LIMIT if extra else RunStatus.COMPLETED)
        assert len(model.requests) == result.step_count == 1 - extra


def test_sliding_window_removes_whole_turns_without_mutating_history():
    output = {"type": "function_call_output", "call_id": "one", "output": '{"result":4096}'}
    old = [{"role": "user", "content": "以前"}, REPLY]
    recent = [QUESTION, CALL, output, REPLY]
    original = deepcopy([*old, *recent])
    budget = estimate_tokens("", [*recent, QUESTION], ())
    manager = ContextManager(window_tokens=budget + 80, output_tokens=80)
    turns = manager.turns([*old, *recent])
    window = manager.build("", [], turns, [QUESTION], "旧的背景")
    assert window.items == [*recent, QUESTION]
    assert window.input_tokens == budget and window.omitted_turns == 1
    assert [*old, *recent] == original
    smaller = ContextManager(window_tokens=budget + 79, output_tokens=80)
    assert smaller.build("", [], turns, [QUESTION]).items == [QUESTION]


def test_default_window_keeps_six_complete_turns_even_with_spare_tokens():
    manager = ContextManager()
    history = [
        {"role": role, "content": str(n)}
        for n in range(9) for role in ("user", "assistant")
    ]
    window = manager.build("规则", [TOOL], manager.turns(history), [QUESTION])
    assert window.items == [*history[-12:], QUESTION]
    assert window.omitted_turns == 3
    assert window.input_tokens == estimate_tokens("规则", window.items, [TOOL]) < 16_000


def test_summary_updates_batch_only_while_the_extra_turns_fit():
    config = ContextManager()
    turns = [[{"role": "user", "content": str(n)}, REPLY] for n in range(10)]
    deferred = config.build("", (), turns[:9], [QUESTION], "摘要")
    assert deferred.omitted_turns == 0
    assert config.build("", (), turns, [QUESTION], "摘要").omitted_turns == 4
    tight = ContextManager(window_tokens=deferred.input_tokens + 99, output_tokens=100)
    flushed = tight.build("", (), turns[:9], [QUESTION], "摘要")
    assert flushed.omitted_turns == 3 and flushed.input_tokens <= tight.input_limit


def test_large_result_is_reencoded_as_json_and_current_protocol_items_survive():
    opaque = {"type": "reasoning", "summary": [], "encrypted_content": "opaque"}
    llm = MockLLMAdapter([ModelResponse((opaque, CALL)), FINAL])
    data = {"success": True, "data": "中文、emoji 🌨️、引号 \"、换行\n" * 400, "call_id": "one"}
    handler = AsyncMock(return_value=data)
    original = deepcopy(data)
    # Reserve room for the fixed protocol plus a small preview in either counting mode.
    fixed_cost = estimate_tokens("请查询", [QUESTION, opaque, CALL], [TOOL])
    limits = ContextManager(window_tokens=fixed_cost + 320 + 128, output_tokens=128)
    runtime = AgentRuntime(llm, instructions="请查询", context=limits)
    result = asyncio.run(runtime.run("查询", tools=[TOOL], execute_tool=handler))
    assert result.status == RunStatus.COMPLETED and data == original
    assert len(llm.requests) == 2
    for request in llm.requests:
        assert estimate_tokens(**request) <= limits.input_limit
    user, reasoning, call, output = llm.requests[1]["items"]
    assert (user, reasoning, call) == (QUESTION, opaque, CALL)
    assert output["call_id"] == call["call_id"]
    preview = json.loads(output["output"])
    assert preview["truncated"] and preview["success"] and preview["preview"]
    assert "�" not in preview["preview"]


def test_required_protocol_items_too_large_stop_before_second_request():
    opaque = {"type": "reasoning", "summary": [], "encrypted_content": "opaque!" * 800}
    llm = MockLLMAdapter([ModelResponse((opaque, CALL)), FINAL])
    limits = ContextManager(window_tokens=800, output_tokens=100)
    runtime = AgentRuntime(llm, instructions="查询", context=limits)
    handler = AsyncMock(return_value={})
    result = asyncio.run(runtime.run("查询", tools=[TOOL], execute_tool=handler))
    assert result.status == RunStatus.CONTEXT_LIMIT
    assert len(llm.requests) == 1 and result.step_count == 1
    handler.assert_not_awaited()


def test_tokenizer_accepts_literal_special_tokens():
    assert tokens("指令 <|endoftext|>") > 0


@pytest.mark.parametrize("explicit", [False, True])
def test_offline_budget_handles_a_missing_cache_or_skips_loading_it(monkeypatch, explicit):
    attempts = []

    def missing(name):
        attempts.append(name)
        raise OSError("no connection")

    monkeypatch.setattr(context.tiktoken, "get_encoding", missing)
    if explicit:
        monkeypatch.setenv("MINI_AGENT_TOKENIZER", "bytes")
    else:
        monkeypatch.delenv("MINI_AGENT_TOKENIZER", raising=False)
    context._encoding.cache_clear()
    try:
        for text in ("abc中文", "☔"):
            assert tokens(text) == len(text.encode("utf-8"))
        assert attempts == ([] if explicit else ["o200k_base"])
    finally:
        context._encoding.cache_clear()


@pytest.mark.parametrize("options", [
    {"recent_turns": 0}, {"window_tokens": 4096}, {"output_tokens": -1},
    {"tool_tokens": 0}, {"summary_tokens": 0},
])
def test_invalid_context_configuration(options):
    with pytest.raises(ValueError):
        ContextManager(**options)
