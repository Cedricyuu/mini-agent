import asyncio
import json
import logging
from dataclasses import replace

import pytest

from app.agent.models import ToolCall
from app.tools.base import Tool, ToolArgs, ToolContext
from app.tools.calculator import CalculatorTool
from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry
from app.tools.search import SearchTool
from app.tools.todo import TodoAddTool, TodoCompleteTool, TodoListTool, TodoStore

CONTEXT = ToolContext("alice", "window-a", "request-a")


def test_registration_exports_independent_strict_schemas():
    registry = ToolRegistry()
    tool = SearchTool()
    registry.register(tool)
    assert registry.get("search") is tool
    assert registry.get("unknown") is None
    (spec,) = registry.specs()
    assert (spec.name, spec.description) == (tool.name, tool.description)
    assert spec.parameters["additionalProperties"] is False
    assert spec.parameters["required"] == ["query", "top_k"]
    limit = spec.parameters["properties"]["top_k"]
    assert {"type": "null"} in limit["anyOf"]
    assert "default" not in limit
    spec.parameters.clear()
    assert registry.specs()[0].parameters["type"] == "object"
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register(SearchTool())


@pytest.mark.parametrize(
    ("field", "value"),
    [("name", "bad name"), ("description", "  "), ("args_model", int), ("timeout_seconds", 0)],
)
def test_invalid_tool_definition_is_rejected(field, value):
    tool = CalculatorTool()
    setattr(tool, field, value)
    with pytest.raises(ValueError):
        ToolRegistry([tool])


def test_rejects_a_schema_that_asks_the_model_for_identity():
    class UnsafeArgs(ToolArgs):
        session_id: str

    tool = CalculatorTool()
    tool.args_model = UnsafeArgs
    with pytest.raises(ValueError, match="identity"):
        ToolRegistry([tool])


@pytest.mark.parametrize(
    ("name", "arguments", "code"),
    [
        ("unknown", {}, "UNKNOWN_TOOL"),
        ("calculator", {}, "INVALID_ARGUMENTS"),
        ("calculator", {"expression": 123}, "INVALID_ARGUMENTS"),
        ("calculator", {"expression": "1/0"}, "DIVISION_BY_ZERO"),
        ("calculator", {"expression": "1", "user_id": "private-value"}, "INVALID_ARGUMENTS"),
    ],
)
def test_executor_reports_errors_without_leaking_inputs(name, arguments, code, caplog):
    executor = ToolExecutor(ToolRegistry([CalculatorTool()]), CONTEXT)
    with caplog.at_level(logging.INFO, logger="app.tools.executor"):
        response = asyncio.run(executor.execute(ToolCall(name, arguments, "call-1")))
    assert response["call_id"] == "call-1" and response["duration_ms"] >= 0
    assert not response["success"] and response["data"] is None
    assert response["error_code"] == code and response["error_message"]
    assert code in caplog.text and "call-1" in caplog.text
    assert "private-value" not in json.dumps(response) + caplog.text


@pytest.mark.parametrize(
    ("behavior", "code"),
    [("hang", "TOOL_TIMEOUT"), ("raise", "TOOL_ERROR"), ("nan", "TOOL_ERROR")],
)
def test_executor_bounds_and_sanitizes_failing_tools(behavior, code):
    class BrokenTool(Tool[ToolArgs]):
        name = "broken"
        description = "Test tool"
        args_model = ToolArgs
        timeout_seconds = 0.02

        async def execute(self, args, context):
            if behavior == "hang":
                await asyncio.Event().wait()
            if behavior == "raise":
                raise RuntimeError("private-value")
            return {"result": float("nan")}

    executor = ToolExecutor(ToolRegistry([BrokenTool()]), CONTEXT)
    response = asyncio.run(executor.execute(ToolCall("broken", {}, "call-2")))
    assert response["error_code"] == code
    assert "private-value" not in json.dumps(response, allow_nan=False)


def test_injected_identity_and_persistent_retries_after_a_status_change(tmp_path):
    store = TodoStore(tmp_path / "test.db")
    registry = ToolRegistry([TodoAddTool(store), TodoCompleteTool(store), TodoListTool(store)])
    executor = ToolExecutor(registry, CONTEXT)

    async def run():
        create = ToolCall("todo_add", {"title": "带伞", "due_date": None}, "1")
        forged = replace(create, arguments={"title": "伪造", "session_id": "window-b"})
        assert (await executor.execute(forged))["error_code"] == "INVALID_ARGUMENTS"
        item = (await executor.execute(create))["data"]
        finished = await executor.execute(ToolCall("todo_complete", {"todo_id": item["id"]}, "2"))
        assert finished["data"]["status"] == "completed"
        replay = await executor.execute(replace(create, call_id="3"))
        assert replay["data"] == finished["data"]
        query = ToolCall("todo_list", {"status": "all"}, "4")
        assert (await executor.execute(query))["data"]["todos"] == [finished["data"]]
        other = ToolExecutor(registry, replace(CONTEXT, session_id="window-b"))
        assert (await other.execute(query))["data"]["todos"] == []

    asyncio.run(run())
