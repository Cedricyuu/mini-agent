"""Follow-ups must work with only SQLite and a fresh runtime on every turn."""

import asyncio
import json

from app.agent.models import FinalAnswer, ModelResponse, RunStatus
from app.agent.runtime import AgentRuntime
from app.llm.mock_client import MockLLMAdapter
from app.session.manager import SessionManager
from app.storage.sessions import SessionStore
from app.tools.base import ToolContext
from app.tools.calculator import CalculatorTool
from app.tools.registry import ToolRegistry
from app.tools.todo import TodoAddArgs, TodoAddTool, TodoCompleteTool, TodoListTool, TodoStore


def answer(text):
    return ModelResponse(({"type": "message", "content": [{"type": "output_text", "text": text}]},))


def call(name, call_id, **arguments):
    return ModelResponse((
        {"type": "reasoning", "summary": [], "encrypted_content": "only-this-step"},
        {"type": "function_call", "name": name, "call_id": call_id, "arguments": json.dumps(arguments)},
    ))


def observation(pair, name):
    request, response = pair
    assert request["type"] == "function_call" and request["name"] == name
    assert response["type"] == "function_call_output"
    assert response["call_id"] == request["call_id"]
    result = json.loads(response["output"])
    assert result["success"]
    return result["data"]


class LocalModel:
    """Derive each decision solely from the actual input sent by the runtime."""

    def __init__(self, decide):
        self.decide = decide

    async def generate(self, *, instructions, items, tools):
        return self.decide(items)


def ask(path, session_id, question, model, *tools):
    manager = SessionManager(SessionStore(path), AgentRuntime(model), ToolRegistry(tools))
    result = asyncio.run(manager.chat("alice", session_id, question))
    assert result.status == RunStatus.COMPLETED
    return result.decision


def test_plain_followup_recovers_both_sides_of_the_conversation(tmp_path):
    path = tmp_path / "agent.sqlite3"
    session_id = SessionStore(path).create_session("alice").id
    ask(path, session_id, "我叫小明。", MockLLMAdapter([answer("你好，小明！")]))

    def recall(items):
        assert items == [
            {"role": "user", "content": "我叫小明。"},
            {"role": "assistant", "content": "你好，小明！"},
            {"role": "user", "content": "我叫什么？"},
        ]
        return answer(items[0]["content"][2:-1])

    assert ask(path, session_id, "我叫什么？", LocalModel(recall)) == FinalAnswer("小明")
    messages = SessionStore(path).history("alice", session_id)
    assert [m.content for m in messages] == ["我叫小明。", "你好，小明！", "我叫什么？", "小明"]
    assert len({m.run_id for m in messages}) == 2


def test_calculator_followup_uses_numeric_result_absent_from_previous_answer(tmp_path):
    path = tmp_path / "agent.sqlite3"
    session_id = SessionStore(path).create_session("alice").id
    first = MockLLMAdapter([call("calculator", "first", expression="128 * 32"), answer("算好了。")])
    ask(path, session_id, "计算 128 × 32", first, CalculatorTool())

    def multiply(items):
        if items[-1].get("role") == "user":
            question, request, response, reply, followup = items
            assert question["content"] == "计算 128 × 32"
            assert reply == {"role": "assistant", "content": "算好了。"}
            assert followup["content"] == "再乘以 0.85"
            assert "only-this-step" not in json.dumps(items)
            assert json.loads(request["arguments"]) == {"expression": "128 * 32"}
            previous = observation((request, response), "calculator")["result"]
            return call("calculator", "second", expression=f"{previous} * 0.85")
        return answer(str(observation(items[-2:], "calculator")["result"]))

    reply = ask(path, session_id, "再乘以 0.85", LocalModel(multiply), CalculatorTool())
    assert reply == FinalAnswer("3481.6")
    rows = SessionStore(path).history("alice", session_id)
    assert [m.role for m in rows] == ["user", "assistant", "tool", "assistant"] * 2
    assert rows[5].tool_arguments == {"expression": "4096 * 0.85"}
    for request, response in [(rows[1], rows[2]), (rows[5], rows[6])]:
        assert request.tool_call_id and request.tool_call_id == response.tool_call_id
        assert request.run_id == response.run_id


def test_todo_followup_completes_the_referenced_item_then_reads_live_state(tmp_path):
    path = tmp_path / "agent.sqlite3"
    session_id = SessionStore(path).create_session("alice").id
    todos = TodoStore(path)
    todos.add(TodoAddArgs(title="交周报"), ToolContext("alice", session_id, "seed"))
    tools = TodoAddTool(todos), TodoCompleteTool(todos), TodoListTool(todos)
    first = MockLLMAdapter([call("todo_add", "add", title="带伞", due_date=None), answer("已记录。")])
    ask(path, session_id, "记一条带伞的待办", first, *tools)

    def complete(items):
        if items[-1].get("role") == "user":
            item = observation(items[1:3], "todo_add")
            assert item["title"] == "带伞" and item["status"] == "pending"
            return call("todo_complete", "complete", todo_id=item["id"])
        item = observation(items[-2:], "todo_complete")
        assert item["status"] == "completed"
        return answer(item["title"])

    def list_pending(items):
        if items[-1].get("role") == "user":
            original = observation(items[1:3], "todo_add")
            finished = observation(items[5:7], "todo_complete")
            assert original["id"] == finished["id"]
            return call("todo_list", "list", status="pending")
        rows = observation(items[-2:], "todo_list")["todos"]
        return answer("、".join(row["title"] for row in rows))

    assert ask(path, session_id, "把刚才那条完成", LocalModel(complete), *tools) == FinalAnswer("带伞")
    assert ask(path, session_id, "还有什么待办？", LocalModel(list_pending), *tools) == FinalAnswer("交周报")
