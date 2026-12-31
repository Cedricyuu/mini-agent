"""Exercise the real runtime and tools with local, deterministic model responses."""

import asyncio
import json
import sys
from datetime import UTC, datetime

import httpx
import pytest
from openai import AsyncOpenAI

from app import __main__ as cli
from app.agent.models import FinalAnswer, ModelResponse, RunStatus
from app.agent.runtime import AgentRuntime
from app.llm.mock_client import MockLLMAdapter
from app.llm.openai_client import OpenAIAdapter
from app.tools.base import ToolContext
from app.tools.builtins import create_registry
from app.tools.calculator import CalculatorTool
from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry
from app.tools.todo import TodoListArgs, TodoStore


def call(name, **arguments):
    return {
        "type": "function_call",
        "name": name,
        "arguments": json.dumps(arguments),
        "call_id": f"call_{name}",
    }


def answer(text):
    return {"type": "message", "content": [{"type": "output_text", "text": text}]}


def model_client(decide, calls):
    def respond(request):
        body = json.loads(request.content)
        items = body["input"]
        last = items[-1]
        observation = None
        if last.get("type") == "function_call_output":
            observation = json.loads(last["output"])
            assert items[-2]["call_id"] == last["call_id"] == observation["call_id"]
            assert observation["success"]
            observation = observation["data"]
        output = decide(body["tools"], observation)
        if output["type"] == "function_call":
            calls.append(output["name"])
        return httpx.Response(200, json={"status": "completed", "output": [output]})

    return AsyncOpenAI(
        api_key="offline", base_url="https://model.test/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )


def test_cli_advertises_all_schemas_and_feeds_search_result_into_calculator(
    tmp_path, monkeypatch, capsys
):
    calls = []

    def decide(tools, data):
        if data is None:
            assert {tool["name"] for tool in tools} == {
                "search", "weather", "calculator", "todo_add", "todo_complete", "todo_list",
            }
            for spec in tools:
                schema = spec["parameters"]
                assert spec["strict"] and spec["description"]
                assert schema["additionalProperties"] is False
                assert schema["required"] == list(schema["properties"])
                assert not {"user_id", "session_id", "request_id"}.intersection(schema["properties"])
            return call("search", query="出差补贴标准", top_k=1)
        if "results" in data:
            assert data["mock"] is True
            daily = data["results"][0]["content"].split("每天 ")[1].split(" 元")[0]
            return call("calculator", expression=f"{daily} * 5")
        return answer(f"按模拟补贴标准，5 天合计 {data['result']} 元。")

    monkeypatch.setattr(cli, "AsyncOpenAI", lambda: model_client(decide, calls))
    monkeypatch.setattr(cli, "DB_PATH", tmp_path / "cli.sqlite3")
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setattr(sys, "argv", ["app", "按公司出差补贴标准，计算出差 5 天的补贴。"])
    asyncio.run(cli.main())
    assert calls == ["search", "calculator"]
    assert capsys.readouterr().out.strip() == "按模拟补贴标准，5 天合计 1000 元。"


@pytest.mark.parametrize("rain", [True, False])
def test_weather_result_controls_whether_a_todo_is_written(tmp_path, rain):
    db_path = tmp_path / "weather.sqlite3"
    context = ToolContext("alice", "weather", "req", now=datetime(2026, 6, 1, 18, tzinfo=UTC))
    calls = []

    def forecast(request):
        if request.url.path == "/v1/search":
            return httpx.Response(200, json={"results": [{
                "name": "北京", "latitude": 39.9, "longitude": 116.4, "timezone": "Asia/Shanghai",
            }]})
        assert request.url.path == "/v1/forecast"
        return httpx.Response(200, json={"daily": {
            "time": [request.url.params["start_date"]],
            "temperature_2m_min": [18], "temperature_2m_max": [25],
            "weather_code": [61 if rain else 0],
            "rain_sum": [1.4 if rain else 0], "showers_sum": [0],
        }})

    def decide(tools, data):
        if data is None:
            return call("weather", city="北京", date="明天")
        if "has_rain" in data:
            if data["has_rain"]:
                return call("todo_add", title="带伞", due_date=data["date"])
            return answer("无雨，未添加待办。")
        return answer(f"已添加待办 {data['title']}。")

    async def run():
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(forecast)) as client,
            model_client(decide, calls) as llm,
        ):
            registry = create_registry(client, db_path)
            executor = ToolExecutor(registry, context)
            return await AgentRuntime(OpenAIAdapter(llm)).run(
                "北京明天下雨就记一条带伞的待办", tools=registry.specs(), execute_tool=executor.execute
            )

    result = asyncio.run(run())
    assert result.status == RunStatus.COMPLETED
    assert calls == (["weather", "todo_add"] if rain else ["weather"])
    assert result.step_count == len(calls) + 1
    rows = TodoStore(db_path).list_todos(TodoListArgs(status="all"), context)["todos"]
    if rain:
        assert result.decision == FinalAnswer("已添加待办 带伞。")
        assert len(rows) == 1 and rows[0]["due_date"] == "2026-06-03"
        assert rows[0]["title"] == "带伞"
    else:
        assert result.decision == FinalAnswer("无雨，未添加待办。")
        assert rows == []


def test_model_can_correct_invalid_arguments_in_the_same_run():
    model = MockLLMAdapter([
        ModelResponse((call("calculator", expression=42),)),
        ModelResponse((call("calculator", expression="6 * 7") | {"call_id": "corrected"},)),
        ModelResponse((answer("42"),)),
    ])
    registry = ToolRegistry([CalculatorTool()])
    executor = ToolExecutor(registry, ToolContext("u", "s", "r"))
    result = asyncio.run(AgentRuntime(model).run(
        "6 × 7", tools=registry.specs(), execute_tool=executor.execute
    ))
    error, corrected = [json.loads(r["items"][-1]["output"]) for r in model.requests[1:]]
    assert error["error_code"] == "INVALID_ARGUMENTS" and "expression" in error["error_message"]
    assert corrected["data"] == {"result": 42}
    assert result.decision == FinalAnswer("42")
