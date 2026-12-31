import asyncio
import json

import httpx
import pytest
from openai import AsyncOpenAI

from app.agent.models import FinalAnswer, RunStatus, TokenUsage, ToolCall, ToolSpec
from app.agent.runtime import AgentRuntime
from app.llm.base import ModelError
from app.llm.openai_client import OpenAIAdapter


def _client(handler) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key="offline-test-key",
        base_url="https://model.test/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def test_responses_round_trip_preserves_tool_call_and_reasoning_items():
    question = {"role": "user", "content": "把 2 翻倍"}
    tool = ToolSpec(
        name="double",
        description="将整数翻倍",
        parameters={
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
            "additionalProperties": False,
        },
    )
    reasoning = {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [{"type": "summary_text", "text": "调用翻倍工具"}],
        "encrypted_content": "opaque-test-value",
    }
    call = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "double",
        "arguments": '{"value":2}',
    }
    answer = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "4", "annotations": []}],
    }
    requests = []

    def respond(request):
        assert request.method == "POST" and request.url.path == "/v1/responses"
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "object": "response",
                "id": f"resp_{len(requests)}",
                "model": "test-model",
                "status": "completed",
                "output": [reasoning, call] if len(requests) == 1 else [answer],
                "usage": {"input_tokens": 25, "output_tokens": 7, "total_tokens": 32},
            },
        )

    async def execute_tool(decision):
        assert decision == ToolCall("double", {"value": 2}, "call_1", "调用翻倍工具")
        return {"result": decision.arguments["value"] * 2}

    async def run():
        async with _client(respond) as client:
            adapter = OpenAIAdapter(client, model="test-model", request_summary=True)
            runtime = AgentRuntime(adapter, instructions="测试")
            return await runtime.run(
                question["content"], tools=[tool], execute_tool=execute_tool
            )

    result = asyncio.run(run())
    initial, followup = requests
    assert initial["input"] == [question]
    assert initial["model"] == "test-model"
    assert initial["instructions"] == "测试"
    assert initial["store"] is False
    assert initial["parallel_tool_calls"] is False
    assert initial["max_output_tokens"] == followup["max_output_tokens"] == 4096
    assert initial["reasoning"]["summary"] == "auto"
    assert initial["tools"] == [
        {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
            "strict": True,
        }
    ]
    assert result.status == RunStatus.COMPLETED
    assert result.usage == TokenUsage(50, 14)
    assert result.decision == FinalAnswer("4")
    assert followup["input"][:3] == [question, reasoning, call]
    tool_result = followup["input"][3]
    assert tool_result["type"] == "function_call_output"
    assert tool_result["call_id"] == call["call_id"]
    assert json.loads(tool_result["output"]) == {"result": 4}


@pytest.mark.parametrize(
    ("usage", "expected"),
    [(None, TokenUsage()), ({"input_tokens": 2}, TokenUsage(2, 0)), ("bad", TokenUsage())],
)
def test_direct_answer_survives_missing_or_invalid_usage(usage, expected):
    def respond(request):
        body = json.loads(request.content)
        assert body["tools"] == []
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "你好"}]}
                ],
                "usage": usage,
            },
        )

    async def run():
        async with _client(respond) as client:
            return await AgentRuntime(OpenAIAdapter(client)).run("你好")

    result = asyncio.run(run())
    assert result.decision == FinalAnswer("你好")
    assert result.usage == expected


@pytest.mark.parametrize(("status", "retryable"), [(400, False), (429, True)])
def test_model_error_classification_without_adapter_retries(status, retryable):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(status, json={"error": {"message": "test error"}})

    async def run():
        async with _client(respond) as client:
            adapter = OpenAIAdapter(client, model="test-model")
            await adapter.generate(
                instructions="测试", items=[{"role": "user", "content": "你好"}], tools=[]
            )

    with pytest.raises(ModelError) as caught:
        asyncio.run(run())
    assert caught.value.retryable is retryable
    assert len(requests) == 1


def test_broken_json_response_returns_a_sanitized_error():
    def respond(request):
        return httpx.Response(
            200, content=b'{"private":"truncated', headers={"Content-Type": "application/json"}
        )

    async def run():
        async with _client(respond) as client:
            return await AgentRuntime(OpenAIAdapter(client)).run("测试")

    result = asyncio.run(run())
    assert result.status == RunStatus.FAILED
    assert result.error == "Malformed model response"


def test_model_timeout_exhausts_only_configured_retries():
    attempts = []

    def respond(request):
        attempts.append(request)
        raise httpx.ReadTimeout("Timed out", request=request)

    async def run():
        async with _client(respond) as client:
            return await AgentRuntime(OpenAIAdapter(client), max_retries=1).run("测试")

    result = asyncio.run(run())
    assert result.status == RunStatus.TIMEOUT
    assert len(attempts) == 2
    assert result.step_count == 1
