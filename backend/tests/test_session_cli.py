import asyncio
import json
import sys
from contextlib import nullcontext

import pytest
from fastapi.testclient import TestClient

from app import __main__ as cli
from app.agent.models import ModelResponse
from app.llm.demo import DemoAdapter
from app.llm.mock_client import MockLLMAdapter
from app.main import create_app


@pytest.fixture
def invoke(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "DB_PATH", tmp_path / "agent.sqlite3")
    monkeypatch.setattr(cli, "AsyncOpenAI", lambda: pytest.fail("Unexpected model client"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MINI_AGENT_SESSION_ID", raising=False)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["app", *args])
        asyncio.run(cli.main())
        return capsys.readouterr().out.strip()

    return run


def answer(text):
    return ModelResponse(({
        "type": "message", "content": [{"type": "output_text", "text": text}]
    },))


def connect_model(monkeypatch, script):
    scripted = MockLLMAdapter(script)
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setattr(cli, "AsyncOpenAI", nullcontext)
    monkeypatch.setattr(cli, "OpenAIAdapter", lambda client, model: scripted)
    return scripted


def test_offline_session_commands_do_not_create_phantom_sessions(invoke):
    assert invoke("--sessions") == "暂无会话。"
    first, second = invoke("--new"), invoke("--new")
    assert first and second and first != second
    assert invoke("--session", first, "--history") == "暂无消息。"
    with pytest.raises(SystemExit):
        invoke("--history", "--session", "missing")
    assert {line.split("\t")[0] for line in invoke("--sessions").splitlines()} == {first, second}


def test_missing_model_key_never_creates_or_writes_a_cli_chat(invoke):
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        invoke("--session", "not-created", "你好")
    assert not cli.DB_PATH.exists()


def test_cli_and_web_can_alternate_in_the_same_persistent_session(invoke, monkeypatch):
    # Use a fresh deterministic model in each client. Only the database is shared.
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setattr(cli, "AsyncOpenAI", nullcontext)
    monkeypatch.setattr(cli, "OpenAIAdapter", lambda client, model: DemoAdapter())
    sid = invoke("--new")
    assert "4096" in invoke("--session", sid, "帮我计算 128 × 32")
    with TestClient(create_app(cli.DB_PATH, DemoAdapter())) as client:
        history = client.get(f"/api/sessions/{sid}/messages").json()
        trace = client.get(f"/api/runs/{history[0]['run_id']}/traces").json()
        assert trace[-1]["event_type"] == "RUN_COMPLETED"
        reply = client.post(f"/api/sessions/{sid}/chat", json={
            "message": "再乘以 0.85", "request_id": "web-followup",
        }).json()
        assert "3481.6" in reply["answer"]
    assert "2959.36" in invoke("--session", sid, "再乘以 0.85")
    assert invoke("--session", sid, "--history").count("工具结果 calculator") == 3


def test_session_selection_and_resume_across_fresh_cli_runs(invoke, monkeypatch):
    model = connect_model(monkeypatch, [
        answer("已记住默认话题"), answer("你好小明"), answer("你好小华"), answer("小明"),
    ])
    invoke("默认话题")
    monkeypatch.setenv("MINI_AGENT_SESSION_ID", "window-1")
    invoke("我叫小明")
    invoke("--session", "window-2", "我叫小华")
    assert invoke("我叫什么？") == "小明"
    assert all(len(req["items"]) == 1 for req in model.requests[:3])
    assert [item["content"] for item in model.requests[-1]["items"]] == [
        "我叫小明", "你好小明", "我叫什么？"
    ]
    monkeypatch.delenv("OPENAI_API_KEY")
    sessions = invoke("--sessions")
    assert "default\t默认话题" in sessions
    assert "window-1\t我叫小明" in sessions and "window-2\t我叫小华" in sessions
    history = invoke("--history")
    assert "我叫什么？" in history and "小华" not in history
    assert "小华" in invoke("--history", "--session", "window-2")


def test_history_includes_the_tool_pair_but_no_provider_metadata(invoke, monkeypatch):
    call = ModelResponse((
        {"type": "reasoning", "summary": [], "encrypted_content": "opaque-test-secret"},
        {"type": "function_call", "name": "calculator", "call_id": "call_x",
         "arguments": json.dumps({"expression": "128 * 32"})},
    ))
    connect_model(monkeypatch, [call, answer("计算完成。")])
    invoke("计算 128 × 32")
    monkeypatch.delenv("OPENAI_API_KEY")
    history = invoke("--history")
    assert history.index("128 * 32") < history.index("4096") < history.index("计算完成。")
    assert "工具调用 calculator" in history and "工具结果 calculator" in history
    assert "opaque-test-secret" not in history


@pytest.mark.parametrize("args", [
    ("--sessions", "--history"), ("--new", "消息"), ("--session", " ", "消息")
])
def test_invalid_command_is_rejected_before_creating_a_database(invoke, args):
    with pytest.raises(SystemExit) as error:
        invoke(*args)
    assert error.value.code == 2
    assert not cli.DB_PATH.exists()
