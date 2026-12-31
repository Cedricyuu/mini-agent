import asyncio
import json
import sqlite3
import threading
from contextlib import closing

import pytest

from app.agent.models import FinalAnswer, ModelResponse, RunStatus, TokenUsage
from app.agent.runtime import AgentRuntime
from app.llm.base import ModelError
from app.llm.mock_client import MockLLMAdapter
from app.session.manager import SessionManager
from app.storage.sessions import SessionError, SessionStore
from app.tools.base import ToolContext
from app.tools.registry import ToolRegistry
from app.tools.todo import TodoAddTool, TodoListArgs, TodoStore


def answer(text):
    return ModelResponse(
        ({"type": "message", "content": [{"type": "output_text", "text": text}]},),
        usage=TokenUsage(9, 2),
    )


def add_todo(title):
    return ModelResponse(({
        "type": "function_call", "name": "todo_add", "call_id": "call_local",
        "arguments": json.dumps({"title": title, "due_date": None}),
    },))


@pytest.fixture
def store(tmp_path):
    return SessionStore(tmp_path / "agent.sqlite3")


def manager(store, model):
    tools = ToolRegistry([TodoAddTool(TodoStore(store.path))])
    return SessionManager(store, AgentRuntime(model), tools)


def test_session_ownership_checked_before_history_or_execution(store):
    sid = store.create_session("alice", "工作").id
    model = MockLLMAdapter([])
    agent = manager(store, model)
    assert store.list_sessions("bob") == []
    with pytest.raises(SessionError):
        store.ensure_session("bob", sid)
    for invalid in [sid, "missing"]:
        with pytest.raises(SessionError):
            store.history("bob", invalid)
        with pytest.raises(SessionError):
            asyncio.run(agent.chat("bob", invalid, "能看到什么？"))
    assert not model.requests and not store.history("alice", sid)
    assert not store.list_sessions("bob")


def test_interleaved_windows_isolate_history_and_todos(store):
    window1 = store.create_session("alice").id
    window2 = store.create_session("alice").id
    model = MockLLMAdapter([
        add_todo("带伞"), answer("已记录带伞"), add_todo("周报"), answer("已记录周报"),
        answer("带伞"), answer("周报"),
    ])
    agent = manager(store, model)
    for sid, question in [
        (window1, "记下带伞"), (window2, "记下周报"), (window1, "刚才记了什么？"), (window2, "刚才记了什么？"),
    ]:
        asyncio.run(agent.chat("alice", sid, question))
    todos = TodoStore(store.path)
    for sid, req, own, other in [
        (window1, model.requests[-2], "带伞", "周报"), (window2, model.requests[-1], "周报", "带伞"),
    ]:
        body = json.dumps(req["items"], ensure_ascii=False)
        assert own in body and other not in body
        context = ToolContext("alice", sid, "inspect")
        (item,) = todos.list_todos(TodoListArgs(), context)["todos"]
        assert item["title"] == own
        assert [m.seq for m in store.history("alice", sid)] == list(range(1, 7))


def test_request_replay_after_restart_does_not_rerun_model_or_tools(store):
    sid = store.create_session("alice").id
    model = MockLLMAdapter([add_todo("提交周报"), answer("记下了")])
    first = manager(store, model)
    original = asyncio.run(first.chat("alice", sid, "提醒我提交周报", request_id="unique"))
    restarted = manager(SessionStore(store.path), model)
    replay = asyncio.run(restarted.chat("alice", sid, "提醒我提交周报", request_id="unique"))
    assert original == replay
    assert replay.usage == TokenUsage(9, 2)
    assert replay.decision == FinalAnswer("记下了")
    with pytest.raises(SessionError):
        asyncio.run(restarted.chat("alice", sid, "另一件事", request_id="unique"))
    assert len(model.requests) == 2
    assert len(store.history("alice", sid)) == 4
    assert store.list_sessions("alice")[0].title == "提醒我提交周报"


def test_reused_model_call_ids_from_different_turns_are_unambiguous_on_replay(store):
    sid = store.create_session("alice").id
    model = MockLLMAdapter([
        add_todo("带伞"), answer("已记录"), add_todo("交周报"), answer("已记录"), answer("两项"),
    ])
    agent = manager(store, model)
    for question in ["记下带伞", "记下交周报", "刚才记了几件事？"]:
        asyncio.run(agent.chat("alice", sid, question))
    items = model.requests[-1]["items"]
    assert items[1]["call_id"] != items[5]["call_id"]
    for index, title in [(1, "带伞"), (5, "交周报")]:
        call, output = items[index:index + 2]
        result = json.loads(output["output"])
        assert call["call_id"] == output["call_id"] == result["call_id"]
        assert result["data"]["title"] == title


def test_failed_turn_retains_evidence_without_polluting_the_next_prompt(store):
    sid = store.create_session("alice").id
    model = MockLLMAdapter([
        answer("你好"), add_todo("提交周报"), ModelError("connection error"), answer("明白了"),
    ])
    agent = manager(store, model)
    asyncio.run(agent.chat("alice", sid, "嗨"))
    failed = asyncio.run(agent.chat("alice", sid, "记录待办"))
    assert failed.status == RunStatus.FAILED
    history = store.history("alice", sid)
    assert [m.status for m in history] == ["completed"] * 2 + ["failed"] * 3
    assert json.loads(history[-1].content)["data"]["title"] == "提交周报"
    asyncio.run(agent.chat("alice", sid, "接着说"))
    assert [item["content"] for item in model.requests[-1]["items"]] == ["嗨", "你好", "接着说"]
    todos = TodoStore(store.path).list_todos(TodoListArgs(), ToolContext("alice", sid, "r"))
    assert len(todos["todos"]) == 1


def test_incomplete_run_after_process_exit_is_recovered_on_next_chat(store):
    sid = store.create_session("alice").id
    store.begin_run("alice", sid, "abandoned", "上次未完成")
    model = MockLLMAdapter([answer("这次成功")])
    agent = manager(SessionStore(store.path), model)
    asyncio.run(agent.chat("alice", sid, "新问题"))
    assert model.requests[0]["items"] == [{"role": "user", "content": "新问题"}]
    assert [m.status for m in store.history("alice", sid)] == [
        "interrupted", "completed", "completed"
    ]


def test_partial_tool_pair_is_rolled_back_on_storage_failure(store):
    sid = store.create_session("alice").id
    with closing(sqlite3.connect(store.path)) as db:
        db.execute("""CREATE TRIGGER refuse_tool BEFORE INSERT ON messages
                      WHEN NEW.role='tool' BEGIN SELECT RAISE(ABORT, 'test'); END""")
    model = MockLLMAdapter([add_todo("交周报")])
    result = asyncio.run(manager(store, model).chat("alice", sid, "记录交周报"))
    assert result.status == RunStatus.FAILED
    (question,) = store.history("alice", sid)
    assert question.role == "user" and question.status == "failed"
    assert not store.history("alice", sid, completed_only=True)


class BlockingModel:
    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.inputs = []

    async def generate(self, *, instructions, items, tools):
        self.inputs.append([item["content"] for item in items])
        if items[-1]["content"] == "第一条":
            self.started.set()
            await self.release.wait()
        return answer("收到" + items[-1]["content"])


@pytest.mark.parametrize("separate_managers", [False, True])
def test_same_session_serializes_while_another_window_can_finish(store, separate_managers):
    sid, other = store.create_session("alice").id, store.create_session("alice").id

    async def run():
        model = BlockingModel()
        agent = manager(store, model)
        neighbor = manager(SessionStore(store.path), model) if separate_managers else agent
        async with asyncio.timeout(5):
            first = asyncio.create_task(agent.chat("alice", sid, "第一条"))
            await model.started.wait()
            second = asyncio.create_task(neighbor.chat("alice", sid, "第二条"))
            await neighbor.chat("alice", other, "独立窗口")
            assert model.inputs == [["第一条"], ["独立窗口"]]
            model.release.set()
            await asyncio.gather(first, second)
        assert model.inputs[-1] == ["第一条", "收到第一条", "第二条"]
        assert [m.content for m in store.history("alice", sid)] == [
            "第一条", "收到第一条", "第二条", "收到第二条"
        ]

    asyncio.run(run())


def test_cancelled_run_releases_session_and_is_not_replayed(store):
    sid = store.create_session("alice").id

    async def run():
        model = BlockingModel()
        agent = manager(store, model)
        async with asyncio.timeout(5):
            pending = asyncio.create_task(agent.chat("alice", sid, "第一条"))
            await model.started.wait()
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert store.history("alice", sid)[0].status == "interrupted"
            await agent.chat("alice", sid, "第二条")
        assert model.inputs[-1] == ["第二条"]
    asyncio.run(run())


def test_cancellation_during_a_database_write_preserves_the_tool_pair(store, monkeypatch):
    sid = store.create_session("alice").id
    started, release = threading.Event(), threading.Event()
    record = store.record_tool

    def delayed_write(*args):
        started.set()
        assert release.wait(5)
        record(*args)

    monkeypatch.setattr(store, "record_tool", delayed_write)

    async def run():
        agent = manager(store, MockLLMAdapter([add_todo("带伞"), answer("下一轮")]))
        task = asyncio.create_task(agent.chat("alice", sid, "添加带伞"))
        try:
            assert await asyncio.to_thread(started.wait, 3)
            task.cancel()
            next_turn = asyncio.create_task(agent.chat("alice", sid, "你好"))
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (await next_turn).status == RunStatus.COMPLETED

    asyncio.run(run())
    messages = store.history("alice", sid)
    assert [m.status for m in messages] == ["interrupted"] * 3 + ["completed"] * 2
    assert messages[1].tool_call_id == messages[2].tool_call_id == "call_local"
