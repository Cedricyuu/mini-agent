"""End-to-end scripted web examples, exercising the real tool and session pipeline."""

import asyncio
import json
from datetime import UTC, datetime

import httpx
import pytest

from app.agent.context import ContextManager
from app.agent.models import RunStatus
from app.agent.runtime import AgentRuntime
from app.llm.demo import DemoAdapter, DemoWeatherTool, seed_demo
from app.session.manager import SessionManager
from app.storage.sessions import SessionStore
from app.tools.base import ToolContext, ToolError
from app.tools.builtins import create_registry
from app.tools.weather import WeatherArgs


@pytest.fixture
def demo(tmp_path):
    store = SessionStore(tmp_path / "demo.sqlite3")
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: pytest.fail("Unexpected HTTP")))
    registry = create_registry(client, store.path, weather=DemoWeatherTool())
    runtime = AgentRuntime(DemoAdapter(), context=ContextManager(recent_turns=1, summary_batch_turns=1))
    yield store, SessionManager(store, runtime, registry)
    asyncio.run(client.aclose())


def ask(manager, session, text):
    result = asyncio.run(manager.chat("local", session.id, text))
    assert result.status == RunStatus.COMPLETED
    assert result.usage.input_tokens > 0 and result.usage.output_tokens > 0
    return result.decision.text


def test_seed_generates_real_runs_once_and_keeps_chat_order(demo):
    store, manager = demo
    asyncio.run(seed_demo(store, manager, "local"))
    sessions = store.list_sessions("local")
    assert [s.title for s in sessions] == ["上海天气与出行提醒", "出差补贴计算", "周报撰写与整理"]
    for session, expected_tools, sample in zip(
        sessions, [["weather", "todo_add"], ["search", "calculator"], ["search"]],
        ["已帮你添加待办", "1000", "周报模板"], strict=True,
    ):
        history = store.history("local", session.id)
        assert [item.tool_name for item in history if item.role == "tool"] == expected_tools
        assert history[-1].status == "completed" and sample in history[-1].content
    rainy = store.history("local", sessions[0].id)
    weather, todo = [json.loads(m.content)["data"] for m in rainy if m.role == "tool"]
    assert weather["mock"] and weather["has_rain"] and weather["rain_mm"] == 3.2
    assert todo["title"] == "出门记得带伞" and todo["due_date"] == weather["date"]
    restarted = SessionStore(store.path)
    asyncio.run(seed_demo(restarted, manager, "local"))
    assert restarted.list_sessions("local") == sessions
    assert restarted.history("local", sessions[0].id) == rainy


def test_todo_completion_uses_the_correct_id_after_compression(demo):
    store, manager = demo
    asyncio.run(seed_demo(store, manager, "local"))
    original = store.list_sessions("local")[0]
    other = store.create_session("local")
    assert "没有未完成" in ask(manager, other, "我的待办有哪些？")
    assert "小雨" in ask(manager, other, "上海明天会下雨吗？")
    assert "没有未完成" in ask(manager, other, "我的待办有哪些？")
    ask(manager, other, "帮我查一下上海明天的天气，如果下雨就记个带伞的待办。")
    assert "带伞" in ask(manager, other, "我的待办有哪些？")
    assert "已完成" in ask(manager, other, "把刚才的待办标为完成")
    assert "没有未完成" in ask(manager, other, "我的待办有哪些？")
    assert "带伞" in ask(manager, original, "我的待办有哪些？")


def test_followup_reads_last_computed_value_and_unknown_input_discloses_demo(demo):
    store, manager = demo
    session = store.create_session("local")
    assert "4096" in ask(manager, session, "帮我计算 128 × 32")
    assert "本地演示" in ask(manager, session, "你好")
    assert "3481.6" in ask(manager, session, "再乘以 0.85")
    assert store.get_session("local", session.id).summary_until_seq > 0
    assert "本地演示" in ask(manager, session, "给我查一下航班")
    assert "没有计算结果" in ask(manager, store.create_session("local"), "再乘以 0.85")


def test_local_and_model_checkpoints_alternate_across_restarts(demo):
    store, manager = demo
    session = store.create_session("local")
    config = manager.runtime.context
    examples = [
        ("我叫小林。", "小林", None),
        ("帮我计算 128 × 32", "4096", None),
        ("我叫小周。", "小周", "local"),
        ("再乘以 0.85", "3481.6", "model"),
        ("我叫什么名字？", "你叫小周。", "local"),
        ("再乘以 0.85", "2959.36", "model"),
        ("我叫什么名字？", "你叫小周。", "local"),
    ]
    for index, (question, expected, method) in enumerate(examples):
        restored = SessionStore(store.path)
        runtime = AgentRuntime(DemoAdapter(), context=config)
        agent = SessionManager(restored, runtime, manager.registry)
        result = asyncio.run(agent.chat("local", session.id, question, request_id=str(index)))
        assert result.status == RunStatus.COMPLETED and expected in result.decision.text
        run = restored.get_run_by_request("local", session.id, str(index))
        events = restored.traces("local", run["id"])
        updates = [e["details"] for e in events if e["event_type"] == "CONTEXT_COMPRESSED"]
        assert [u["method"] for u in updates] == ([method] if method else [])
        if method:
            assert updates[0]["requests"] == int(method == "model")
            assert updates[0]["covered_turns"] == 1
        assert all(not e["details"]["uncovered_turns"] for e in events
                   if e["event_type"] == "CONTEXT_BUILT")


def test_plain_chat_tracks_corrections_across_summary_and_session_boundaries(demo):
    store, manager = demo
    a, b = store.create_session("local"), store.create_session("local")
    ask(manager, a, "我叫小林。")
    assert ask(manager, a, "我叫什么名字？") == "你叫小林。"
    assert "还没" in ask(manager, b, "我叫什么名字？")
    ask(manager, a, "我叫小周。")
    ask(manager, a, "你好")
    assert ask(manager, a, "我叫什么名字？") == "你叫小周。"
    assert store.get_session("local", a.id).summary_until_seq >= 6
    assert all(m.tool_name is None for m in store.history("local", a.id))
    assert "还没" in ask(manager, b, "我叫什么名字？")


def test_weather_is_explicitly_simulated_and_uses_shanghai_calendar():
    tool = DemoWeatherTool()
    context = ToolContext("local", "s", "r", now=datetime(2026, 12, 30, 16, tzinfo=UTC))
    forecast = asyncio.run(tool.execute(WeatherArgs(city="上海", date="明天"), context))
    assert forecast["date"] == "2027-01-01" and forecast["source"] == "模拟天气"
    with pytest.raises(ToolError):
        asyncio.run(tool.execute(WeatherArgs(city="北京", date="明天"), context))
