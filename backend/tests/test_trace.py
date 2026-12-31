"""Trace assertions use the same session and SQLite paths as the CLI and web app."""

import asyncio
import json

import pytest

from app.agent.context import ContextManager
from app.agent.models import ModelResponse, RunStatus, TokenUsage
from app.agent.runtime import AgentRuntime
from app.llm.base import ModelError
from app.llm.mock_client import MockLLMAdapter
from app.session.manager import SessionManager
from app.storage.sessions import RequestConflict, SessionNotFound, SessionStore
from app.tools.calculator import CalculatorTool
from app.tools.registry import ToolRegistry
from app.trace.recorder import TraceEvent


@pytest.fixture
def store(tmp_path):
    store = SessionStore(tmp_path / "agent.sqlite3")
    store.ensure_session("alice", "window")
    return store


def agent(store, model, **options):
    return SessionManager(store, AgentRuntime(model, **options), ToolRegistry([CalculatorTool()]))


def call(expression="128 * 32"):
    return ModelResponse(
        (
            {
                "type": "reasoning", "encrypted_content": "private-protocol-data",
                "summary": [{"type": "summary_text", "text": "使用计算器核对乘积"}],
            },
            {"type": "function_call", "name": "calculator", "call_id": "one",
             "arguments": json.dumps({"expression": expression})},
        ), usage=TokenUsage(10, 3),
    )


def answer(text="完成"):
    return ModelResponse(
        ({"type": "message", "content": [{"type": "output_text", "text": text}]},),
        usage=TokenUsage(13, 4),
    )


def read(store, request="r"):
    run = store.get_run_by_request("alice", "window", request)
    return run, store.traces("alice", run["id"])


def test_tool_trace_persists_in_order_and_replay_is_idempotent(store):
    model = MockLLMAdapter([call(), answer("4096")])
    question = "帮我计算 128 乘以 32"
    result = asyncio.run(agent(store, model).chat("alice", "window", question, request_id="r"))
    run, events = read(SessionStore(store.path))
    assert run == store.get_run("alice", run["id"])
    assert [event["event_type"] for event in events] == [
        "RUN_STARTED", "CONTEXT_BUILT", "LLM_REQUEST", "LLM_RESPONSE",
        "TOOL_STARTED", "TOOL_COMPLETED", "CONTEXT_BUILT", "LLM_REQUEST",
        "LLM_RESPONSE", "RUN_COMPLETED",
    ]
    assert [event["step_index"] for event in events] == [0, 1, 1, 1, 1, 1, 2, 2, 2, 2]
    assert [event["id"] for event in events] == sorted({event["id"] for event in events})
    assert all(event["run_id"] == run["id"] for event in events)
    assert run["duration_ms"] == events[-1]["duration_ms"] >= 0
    assert run["step_count"] == 2 and (run["input_tokens"], run["output_tokens"]) == (23, 7)
    assert events[1]["details"]["tool_count"] == 1
    assert events[1]["details"]["estimated_input"] < events[1]["details"]["input_limit"]
    assert events[3]["details"]["summary"] == "使用计算器核对乘积"
    assert events[3]["details"]["decision"] == "tool_call"
    assert events[4]["tool_name"] == events[5]["tool_name"] == "calculator"
    assert events[4]["details"]["arguments"] == {"expression": "128 * 32"}
    assert events[5]["details"]["result"]["data"] == {"result": 4096}
    assert events[-2]["details"]["decision"] == "final_answer"
    assert "private-protocol-data" not in str(events) and question not in str(events)
    replay = asyncio.run(agent(store, model).chat("alice", "window", question, request_id="r"))
    assert replay == result and read(store) == (run, events)
    with pytest.raises(RequestConflict):
        asyncio.run(agent(store, model).chat("alice", "window", "另一条消息", request_id="r"))
    assert len(model.requests) == 2


def test_unknown_and_unowned_runs_are_not_visible(store):
    run = store.begin_run("alice", "window", "r", "用户消息")
    for user, run_id in [("bob", run.id), ("alice", "missing")]:
        with pytest.raises(SessionNotFound):
            store.get_run(user, run_id)
        with pytest.raises(SessionNotFound):
            store.traces(user, run_id)
    for user, request in [("bob", "r"), ("alice", "missing")]:
        with pytest.raises(SessionNotFound):
            store.get_run_by_request(user, "window", request)


def test_redaction_and_size_limits_apply_before_storage(store):
    run = store.begin_run("alice", "window", "r", "private question")
    store.record_trace(run, TraceEvent("TOOL_COMPLETED", 1, details={
        "arguments": {"api_key": "secret-data", "nested": {"password": "password-data"}},
        "result": {"data": ["Bearer private-key", "sk-sensitive-value", "x" * 10000]},
    }))
    _, events = read(store)
    payload = str(events[-1]["details"])
    assert "redacted" in payload and events[-1]["details"]["truncated"]
    assert len(payload) < 3000
    for secret in ["secret-data", "password-data", "private-key", "sk-sensitive-value"]:
        assert secret not in payload
        assert secret.encode() not in store.path.read_bytes()

    store.record_trace(run, TraceEvent("TOOL_COMPLETED", 2, details={
        "arguments": {"query": "搜索"},
        "result": {"success": True, "data": ["x" * 2000] * 500},
    }))
    large = read(store)[1][-1]["details"]
    assert large["result"]["success"] and large["truncated"]
    assert len(json.dumps(large)) < 8192


def test_retry_and_tool_error_remain_visible_after_success(store):
    model = MockLLMAdapter([ModelError("private network error", retryable=True), call("10 / 0"), answer()])
    asyncio.run(agent(store, model).chat("alice", "window", "计算", request_id="r"))
    run, events = read(store)
    assert run["status"] == "completed" and run["step_count"] == 2
    retry, = [e for e in events if e["event_type"] == "RETRY"]
    failed, = [e for e in events if e["event_type"] == "TOOL_FAILED"]
    assert retry["step_index"] == 1 and retry["details"]["attempt"] == 1
    assert failed["status"] == "failed"
    assert failed["details"]["result"]["error_code"] == "DIVISION_BY_ZERO"
    assert "private network error" not in str(events)


def test_compression_and_token_usage_are_recorded_without_copying_summary(store):
    model = MockLLMAdapter([answer(), answer(), answer("private summary"), answer()])
    runtime = agent(store, model, context=ContextManager(recent_turns=1, local_summary_tokens=0))
    for request in ("a", "b", "r"):
        asyncio.run(runtime.chat("alice", "window", request, request_id=request))
    run, events = read(store)
    assert events[1]["event_type"] == "CONTEXT_COMPRESSED"
    assert events[1]["details"]["covered_turns"] == 1
    assert events[2]["details"]["recent_turns"] == 1
    assert run["input_tokens"] == 26 and run["output_tokens"] == 8
    assert "private summary" not in str(events)


@pytest.mark.parametrize("cancel", [True, False])
def test_running_progress_visible_before_cancel_or_timeout(store, cancel):
    class SlowModel:
        started = asyncio.Event()

        async def generate(self, **kwargs):
            self.started.set()
            await asyncio.Event().wait()

    async def run():
        model = SlowModel()
        runtime = agent(store, model, model_timeout=5 if cancel else 0.15, max_retries=0)
        async with asyncio.timeout(3):
            pending = asyncio.create_task(runtime.chat("alice", "window", "查询", request_id="r"))
            await model.started.wait()
            active, before = read(store)
            assert active["status"] == "running" and active["step_count"] == 1
            assert before[-1]["event_type"] == "LLM_REQUEST"
            if cancel:
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
            else:
                assert (await pending).status == RunStatus.TIMEOUT

    asyncio.run(run())
    finished, events = read(store)
    assert finished["status"] == ("interrupted" if cancel else "timeout")
    assert events[-1]["event_type"] == "RUN_FAILED"
    assert events[-1]["details"]["status"] == finished["status"]
    assert events[-1]["step_index"] == 1


def test_lost_worker_is_marked_interrupted_exactly_once(store):
    store.begin_run("alice", "window", "r", "关闭窗口")
    store.begin_run("alice", "window", "new", "继续聊")
    store.begin_run("alice", "window", "next", "再次提问")
    run, events = read(store)
    assert run["status"] == "interrupted"
    assert [e["event_type"] for e in events] == ["RUN_STARTED", "RUN_FAILED"]
