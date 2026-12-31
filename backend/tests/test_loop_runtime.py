import asyncio
from unittest.mock import AsyncMock

import pytest

from app.agent.models import ModelResponse, RunStatus, ToolSpec
from app.agent.runtime import AgentRuntime
from app.llm.mock_client import MockLLMAdapter


TOOLS = [ToolSpec(name, "查询状态", {"type": "object", "properties": {}}) for name in ("check", "other")]
ANSWER = ModelResponse(({"type": "message", "content": [{"type": "output_text", "text": "完成"}]},))


def calls(*names):
    return [
        ModelResponse(({
            "type": "function_call", "name": name, "arguments": "{}", "call_id": f"call_{index}"
        },))
        for index, name in enumerate(names)
    ]


@pytest.mark.parametrize("response", [
    {"success": True, "data": {"status": "等待中"}},
    {"success": False, "error_code": "UNAVAILABLE", "error_message": "服务不可用"},
])
def test_stops_after_three_identical_observations_before_another_model_request(response):
    model = MockLLMAdapter([*calls("check", "check", "check"), ANSWER])
    handler = AsyncMock(side_effect=[
        response | {"call_id": f"call_{i}", "duration_ms": i + 1} for i in range(3)
    ])
    result = asyncio.run(AgentRuntime(model).run("查询", tools=TOOLS, execute_tool=handler))
    assert result.status == RunStatus.LOOP_DETECTED
    assert "check" in result.error
    assert result.step_count == len(model.requests) == handler.await_count == 3


def test_changing_results_allow_further_model_steps():
    model = MockLLMAdapter([*calls("check", "check", "check"), ANSWER])
    handler = AsyncMock(side_effect=[{"data": n} for n in [1, 2, 3]])
    result = asyncio.run(AgentRuntime(model, max_repeats=2).run(
        "查询进度", tools=TOOLS, execute_tool=handler
    ))
    assert result.status == RunStatus.COMPLETED
    assert result.step_count == 4 and handler.await_count == 3


def test_repetition_counter_belongs_to_one_run_even_when_reusing_the_runtime():
    model = MockLLMAdapter([*calls("check"), ANSWER, *calls("check"), ANSWER])
    runtime = AgentRuntime(model, max_repeats=2)
    handler = AsyncMock(return_value={"success": True})
    for _ in range(2):
        result = asyncio.run(runtime.run("查询", tools=TOOLS, execute_tool=handler))
        assert result.status == RunStatus.COMPLETED
    assert handler.await_count == 2 and len(model.requests) == 4


def test_alternating_tools_cannot_bypass_step_limit():
    model = MockLLMAdapter(calls("check", "other", "check", "other", "check"))
    runtime = AgentRuntime(model, max_steps=5, max_repeats=2)
    handler = AsyncMock(return_value={"success": True})
    result = asyncio.run(runtime.run("查询", tools=TOOLS, execute_tool=handler))
    assert result.status == RunStatus.MAX_STEPS_REACHED
    assert result.step_count == len(model.requests) == 5
    assert [c.args[0].name for c in handler.await_args_list] == ["check", "other"] * 2
