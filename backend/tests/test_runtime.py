import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from app.agent.models import FinalAnswer, ModelResponse, RunStatus, TokenUsage, ToolCall, ToolSpec
from app.agent.runtime import AgentRuntime
from app.llm.base import ModelError
from app.llm.mock_client import MockLLMAdapter


WEATHER = ToolSpec(
    "weather",
    "查询城市天气",
    {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
)
CALL = {
    "type": "function_call",
    "call_id": "call_1",
    "name": "weather",
    "arguments": '{"city":"北京"}',
}
ANSWER = ModelResponse(
    output=({"type": "message", "content": [{"type": "output_text", "text": "你好"}]},),
    usage=TokenUsage(8, 2),
)


def test_direct_answer_and_runs_do_not_share_history():
    model = MockLLMAdapter([ANSWER, ANSWER])
    runtime = AgentRuntime(model, instructions="直接回答")
    handler = AsyncMock()
    first = asyncio.run(runtime.run("早上好", tools=[WEATHER], execute_tool=handler))
    second = asyncio.run(runtime.run("你好"))

    assert first.status == second.status == RunStatus.COMPLETED
    assert first.decision == second.decision == FinalAnswer("你好")
    assert first.step_count == second.step_count == 1
    assert first.usage == second.usage == TokenUsage(8, 2)
    assert model.requests[1] == {
        "instructions": "直接回答",
        "items": [{"role": "user", "content": "你好"}],
        "tools": [],
    }
    handler.assert_not_awaited()


def test_tool_request_without_handler_is_not_reported_as_completed():
    model = MockLLMAdapter([ModelResponse((CALL,))])
    result = asyncio.run(AgentRuntime(model).run("北京天气", tools=[WEATHER]))
    assert result.status == RunStatus.TOOL_REQUESTED
    assert result.decision == ToolCall("weather", {"city": "北京"}, "call_1")
    assert len(model.requests) == 1


def test_handler_results_are_paired_and_only_the_model_request_is_retried():
    reasoning = {"type": "reasoning", "summary": [], "encrypted_content": "opaque"}
    shanghai = CALL | {"call_id": "call_2", "arguments": '{"city":"上海"}'}
    final = {"type": "message", "content": [{"type": "output_text", "text": "北京有雨，上海晴"}]}
    model = MockLLMAdapter([
        ModelResponse((reasoning, CALL), usage=TokenUsage(10, 5)),
        ModelError("temporary connection error", retryable=True),
        ModelResponse((shanghai,), usage=TokenUsage(20, 5)),
        ModelResponse((final,), usage=TokenUsage(30, 7)),
    ])
    handler = AsyncMock(side_effect=[{"weather": "雨"}, {"weather": "晴"}])
    result = asyncio.run(
        AgentRuntime(model).run("对比北京和上海天气", tools=[WEATHER], execute_tool=handler)
    )
    assert result.status == RunStatus.COMPLETED
    assert result.decision == FinalAnswer("北京有雨，上海晴")
    assert result.step_count == 3
    assert result.usage == TokenUsage(60, 17)
    assert handler.await_count == 2
    assert len(model.requests[0]["items"]) == 1
    assert model.requests[1] == model.requests[2]
    assert all(request["tools"] == [WEATHER] for request in model.requests)
    items = model.requests[-1]["items"]
    assert items[1:3] == [reasoning, CALL]
    assert items[4] == shanghai
    for item, call_id, weather in [(items[3], "call_1", "雨"), (items[5], "call_2", "晴")]:
        assert item["type"] == "function_call_output"
        assert item["call_id"] == call_id
        assert json.loads(item["output"]) == {"weather": weather}


@pytest.mark.parametrize(
    "response",
    [
        ModelResponse((CALL | {"name": "unavailable"},)),
        ModelResponse((CALL | {"arguments": "{"},)),
        ModelResponse((CALL,), status="incomplete"),
        ModelError("bad request"),
    ],
)
def test_invalid_decisions_and_permanent_errors_stop_before_execution(response):
    model = MockLLMAdapter([response])
    handler = AsyncMock()
    result = asyncio.run(AgentRuntime(model).run("查天气", tools=[WEATHER], execute_tool=handler))
    assert result.status == RunStatus.FAILED
    assert result.error and result.decision is None
    assert len(model.requests) == 1
    handler.assert_not_awaited()


@pytest.mark.parametrize(
    ("second_id", "expected"),
    [("call_1", RunStatus.FAILED), ("call_2", RunStatus.MAX_STEPS_REACHED)],
)
def test_repeated_id_or_last_step_never_performs_an_extra_action(second_id, expected):
    model = MockLLMAdapter([ModelResponse((CALL,)), ModelResponse((CALL | {"call_id": second_id},))])
    handler = AsyncMock(return_value={"weather": "晴"})
    runtime = AgentRuntime(model, max_steps=2)
    result = asyncio.run(runtime.run("查天气", tools=[WEATHER], execute_tool=handler))
    assert result.status == expected
    assert result.step_count == len(model.requests) == 2
    handler.assert_awaited_once()


def test_handler_exception_is_not_retried_or_exposed():
    model = MockLLMAdapter([ModelResponse((CALL,))])
    handler = AsyncMock(side_effect=ValueError("private debug details"))
    result = asyncio.run(AgentRuntime(model).run("查天气", tools=[WEATHER], execute_tool=handler))
    assert result.status == RunStatus.FAILED
    assert "private" not in result.error
    handler.assert_awaited_once()


def test_run_timeout_interrupts_an_unresponsive_handler():
    async def hang(_call):
        await asyncio.Event().wait()

    runtime = AgentRuntime(MockLLMAdapter([ModelResponse((CALL,))]), run_timeout=0.03)
    result = asyncio.run(runtime.run("查天气", tools=[WEATHER], execute_tool=hang))
    assert result.status == RunStatus.TIMEOUT
    assert result.step_count == 1


def test_invalid_input_is_rejected_before_calling_the_model():
    model = MockLLMAdapter([])
    runtime = AgentRuntime(model)
    with pytest.raises(ValueError):
        asyncio.run(runtime.run("   "))
    with pytest.raises(ValueError):
        asyncio.run(runtime.run("查天气", tools=[WEATHER, WEATHER]))
    assert not model.requests
