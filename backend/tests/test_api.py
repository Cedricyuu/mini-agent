"""Exercise the ASGI app with real sessions, tools and SQLite, using no network."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from app.agent.models import ModelResponse, TokenUsage
from app.llm.base import ModelError
from app.llm.mock_client import MockLLMAdapter
from app.main import create_app


def answer(text):
    return ModelResponse(
        ({"type": "message", "content": [{"type": "output_text", "text": text}]},),
        usage=TokenUsage(8, 2),
    )


def new(client, title=None):
    response = client.post("/api/sessions", json={"title": title} if title else {})
    assert response.status_code == 201
    return response.json()["id"]


def send(client, session_id, message, request_id="req1"):
    return client.post(
        f"/api/sessions/{session_id}/chat", json={"message": message, "request_id": request_id}
    )


def test_demo_seeds_once_and_is_isolated_from_configured_model(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.BACKEND", tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with TestClient(create_app()) as client:
        assert client.get("/api/config").json()["demo"] is True
        samples = client.get("/api/sessions").json()
        assert samples and (tmp_path / "data" / "demo.sqlite3").is_file()
        assert not (tmp_path / "data" / "agent.sqlite3").exists()
        for sample in samples:
            history = client.get(f"/api/sessions/{sample['id']}/messages").json()
            assert history[-1]["role"] == "assistant"
            assert any(m["role"] == "tool" for m in history)
    with TestClient(create_app()) as client:
        assert client.get("/api/sessions").json() == samples

    monkeypatch.setenv("OPENAI_API_KEY", "private-test-key")
    monkeypatch.setenv("OPENAI_MODEL", "configured-model")
    with TestClient(create_app()) as client:
        config = client.get("/api/config")
        assert not config.json()["demo"] and config.json()["model"] == "configured-model"
        assert "private-test-key" not in config.text
        assert client.get("/api/sessions").json() == []
        assert (tmp_path / "data" / "agent.sqlite3").is_file()


def test_configured_sdk_receives_schemas_and_continues_after_a_real_tool(tmp_path, monkeypatch):
    """Go through the production web configuration, mocking only the model HTTP transport."""
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    monkeypatch.setenv("OPENAI_MODEL", "acceptance-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://model.test/v1")
    requests = []
    opaque = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque-data"}
    call = {
        "type": "function_call", "id": "fc_1", "call_id": "call_1",
        "name": "calculator", "arguments": '{"expression":"37 * 19"}',
    }

    def respond(request):
        requests.append(request)
        body = json.loads(request.content)
        if len(requests) == 1:
            output = [opaque, call]
        else:
            observation = json.loads(body["input"][-1]["output"])
            output = [{"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": str(observation["data"]["result"])},
            ]}]
        return httpx.Response(200, json={"status": "completed", "output": output})

    def sdk():
        return AsyncOpenAI(http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))

    monkeypatch.setattr("app.main.AsyncOpenAI", sdk)
    with TestClient(create_app(tmp_path / "configured.db")) as client:
        config = client.get("/api/config").json()
        assert config["model"] == "acceptance-model" and not config["demo"]
        sid = new(client)
        result = send(client, sid, "请用计算器求 37 乘以 19。").json()
        assert result["status"] == "completed" and result["answer"] == "703"
        initial, continuation = requests
        for request in requests:
            assert request.method == "POST" and str(request.url) == "https://model.test/v1/responses"
            assert request.headers["Authorization"] == "Bearer offline-test-key"
            body = json.loads(request.content)
            assert body["model"] == "acceptance-model" and body["store"] is False
            assert body["parallel_tool_calls"] is False
            assert {t["name"] for t in body["tools"]} == set(config["tools"])
            assert all(t["strict"] and t["description"] and t["parameters"] for t in body["tools"])
        items = json.loads(continuation.content)["input"]
        assert items[:-1] == json.loads(initial.content)["input"] + [opaque, call]
        assert items[-1]["type"] == "function_call_output" and items[-1]["call_id"] == "call_1"
        events = client.get(f"/api/runs/{result['run_id']}/traces").json()
        assert [e["tool_name"] for e in events if e["event_type"] == "TOOL_COMPLETED"] == ["calculator"]
        history = client.get(f"/api/sessions/{sid}/messages").json()
        for private in ("opaque-data", "offline-test-key"):
            assert private not in str([config, history, events, result])


@pytest.mark.parametrize(("status", "steps", "calls"), [
    ("context_limit", 0, 0),
    ("loop_detected", 3, 3),
    ("max_steps_reached", 8, 7),
])
def test_limits_have_terminal_traces_and_do_not_poison_next_turn(tmp_path, status, steps, calls):
    decisions = [
        ModelResponse(({
            "type": "function_call", "call_id": f"call_{i}", "name": "calculator",
            "arguments": json.dumps({"expression": "3 + 1" if status == "loop_detected" else f"{i} + 1"}),
        },)) for i in range(steps)
    ]
    model = MockLLMAdapter([*decisions, answer("已恢复")])
    question = "你好🌧" * 10_000 if status == "context_limit" else "执行计算"
    with TestClient(create_app(tmp_path / "limits.db", model)) as client:
        sid = new(client)
        result = send(client, sid, question).json()
        assert result["status"] == status and result["error"] and result["answer"] is None
        run_path = f"/api/runs/{result['run_id']}"
        assert client.get(run_path).json()["step_count"] == len(model.requests) == steps
        events = client.get(run_path + "/traces").json()
        assert events[-1]["event_type"] == "RUN_FAILED" and events[-1]["details"]["status"] == status
        assert sum(e["event_type"] == "TOOL_STARTED" for e in events) == calls
        assert send(client, sid, question).json() == result
        assert client.get(run_path + "/traces").json() == events
        assert send(client, sid, "继续", "new-request").json()["answer"] == "已恢复"
        assert model.requests[-1]["items"] == [{"role": "user", "content": "继续"}]


def test_sessions_and_followups_survive_restart_without_mixing_history(tmp_path, monkeypatch):
    path = tmp_path / "chat.sqlite3"
    monkeypatch.setenv("OPENAI_API_KEY", "private-test-key")
    first = MockLLMAdapter([answer("你好小明"), answer("已收到")])
    with TestClient(create_app(path, first)) as client:
        config = client.get("/api/config")
        assert "private-test-key" not in config.text and not config.json()["demo"]
        assert set(config.json()["tools"]) == {
            "search", "calculator", "weather", "todo_add", "todo_complete", "todo_list",
        }
        a, b = new(client), new(client, "周报")
        assert client.get(f"/api/sessions/{a}/messages").json() == []
        assert send(client, a, "我叫小明").json()["answer"] == "你好小明"
        assert send(client, b, "整理工作周报").json()["status"] == "completed"
        assert len(first.requests[-1]["items"]) == 1

    model = MockLLMAdapter([answer("小明")])
    with TestClient(create_app(path, model)) as client:
        sessions = client.get("/api/sessions").json()
        assert {s["id"]: s["title"] for s in sessions} == {a: "我叫小明", b: "周报"}
        session = client.get(f"/api/sessions/{a}").json()
        assert session["summary_until_seq"] == 0
        assert "user_id" not in session and "summary" not in session
        assert send(client, a, "我叫什么？", "req2").json()["answer"] == "小明"
        assert [m["content"] for m in model.requests[0]["items"]] == ["我叫小明", "你好小明", "我叫什么？"]
        assert [m["content"] for m in client.get(f"/api/sessions/{b}/messages").json()] == [
            "整理工作周报", "已收到"
        ]


def test_tool_trace_and_idempotent_chat(tmp_path):
    decision = ModelResponse((
        {"type": "reasoning", "summary": [], "encrypted_content": "opaque-test-secret"},
        {"type": "function_call", "name": "calculator", "call_id": "call-1",
         "arguments": json.dumps({"expression": "128 * 32"})},
    ))
    followup = ModelResponse((
        {"type": "function_call", "name": "calculator", "call_id": "call-2",
         "arguments": json.dumps({"expression": "4096 * 2"})},
    ))
    model = MockLLMAdapter([decision, answer("4096"), followup, answer("8192")])
    with TestClient(create_app(tmp_path / "chat.db", model)) as client:
        sid = new(client)
        chat = send(client, sid, "128 × 32")
        assert chat.status_code == 200
        run_id = chat.json()["run_id"]
        run = client.get(f"/api/runs/{run_id}").json()
        assert run["status"] == "completed" and run["duration_ms"] >= 0
        assert (run["step_count"], run["input_tokens"], run["output_tokens"]) == (2, 8, 2)
        assert client.get(f"/api/sessions/{sid}/requests/req1").json() == run
        history = client.get(f"/api/sessions/{sid}/messages")
        assert [m["role"] for m in history.json()] == ["user", "assistant", "tool", "assistant"]
        events = client.get(f"/api/runs/{run_id}/traces")
        assert "opaque-test-secret" not in history.text + events.text + chat.text
        sequence = [event["event_type"] for event in events.json()]
        assert sequence[0] == "RUN_STARTED" and sequence[-1] == "RUN_COMPLETED"
        assert sequence.index("TOOL_STARTED") < sequence.index("TOOL_COMPLETED")
        assert all(event["run_id"] == run_id for event in events.json())
        assert send(client, sid, "128 × 32").json() == chat.json()
        assert send(client, sid, "另一个问题").status_code == 409
        assert len(model.requests) == 2
        assert client.get(f"/api/runs/{run_id}/traces").json() == events.json()
        second = send(client, sid, "把刚才的结果翻倍", "req2").json()
        assert second["answer"] == "8192" and second["run_id"] != run_id
        prior = model.requests[2]["items"]
        assert prior[1]["call_id"] == prior[2]["call_id"]
        assert json.loads(prior[2]["output"])["data"]["result"] == 4096
        assert json.loads(model.requests[3]["items"][-1]["output"])["data"]["result"] == 8192


def test_cross_user_access_and_unknown_records_are_hidden(tmp_path):
    path = tmp_path / "chat.db"
    with TestClient(create_app(path, MockLLMAdapter([answer("好的")]), "alice")) as alice:
        sid = new(alice)
        run_id = send(alice, sid, "你好").json()["run_id"]
    model = MockLLMAdapter([])
    with TestClient(create_app(path, model, "bob")) as bob:
        assert bob.get("/api/sessions?user_id=alice").json() == []
        for url in [
            f"/api/sessions/{sid}", f"/api/sessions/{sid}/messages",
            f"/api/sessions/{sid}/requests/req1", f"/api/runs/{run_id}",
            f"/api/runs/{run_id}/traces", "/api/sessions/missing", "/api/runs/missing",
        ]:
            assert bob.get(url).status_code == 404
        assert send(bob, sid, "读取对话").status_code == 404
        assert model.requests == []


def test_polling_run_and_traces_while_chat_is_waiting(tmp_path):
    entered, release = Event(), Event()

    class PausedModel:
        async def generate(self, *, instructions, items, tools):
            entered.set()
            assert await asyncio.to_thread(release.wait, 8)
            return answer("已完成")

    with TestClient(create_app(tmp_path / "chat.db", PausedModel())) as client:
        sid = new(client)
        with ThreadPoolExecutor(max_workers=1) as pool:
            response = pool.submit(send, client, sid, "长任务")
            try:
                assert entered.wait(8)
                run = client.get(f"/api/sessions/{sid}/requests/req1").json()
                assert run["status"] == "running" and run["finished_at"] is None
                events = client.get(f"/api/runs/{run['id']}/traces").json()
                assert events[-1]["event_type"] == "LLM_REQUEST"
            finally:
                release.set()
            assert response.result(timeout=8).json()["run_id"] == run["id"]
            assert client.get(f"/api/runs/{run['id']}").json()["status"] == "completed"


def test_failures_can_be_inspected_without_exposing_credentials(tmp_path):
    model = MockLLMAdapter([ModelError("token=private-secret")])
    with TestClient(create_app(tmp_path / "chat.db", model)) as client:
        response = send(client, new(client), "测试")
        assert response.json()["status"] == "failed" and response.json()["answer"] is None
        run_id = response.json()["run_id"]
        trace = client.get(f"/api/runs/{run_id}/traces")
        assert trace.json()[-1]["event_type"] == "RUN_FAILED"
        assert "private-secret" not in response.text + trace.text


def test_bad_input_does_not_create_a_run_or_inject_an_identity(tmp_path):
    model = MockLLMAdapter([])
    with TestClient(create_app(tmp_path / "chat.db", model)) as client:
        assert client.post("/api/sessions", json={"user_id": "other"}).status_code == 422
        sid = new(client)
        for invalid in [
            {"request_id": "0", "message": "  "},
            {"message": "valid"},
            {"request_id": "a/b", "message": "valid"},
            {"request_id": "valid", "message": [1]},
            {"request_id": "valid", "message": "valid", "user_id": "other"},
            {"request_id": "valid", "message": "valid", "api_key": "private-value"},
        ]:
            response = client.post(f"/api/sessions/{sid}/chat", json=invalid)
            assert response.status_code == 422 and "private-value" not in response.text
        assert client.get(f"/api/sessions/{sid}/messages").json() == [] and not model.requests


def test_frontend_routes_serve_only_the_compiled_files(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>Agent</html>")
    (dist / "assets" / "main.js").write_text("main()")
    (dist / "favicon.svg").write_text("<svg/>")
    with TestClient(create_app(tmp_path / "chat.db", MockLLMAdapter([]), dist=dist)) as client:
        assert client.get("/").text == client.get("/chat/window1").text == "<html>Agent</html>"
        assert client.get("/assets/main.js").text == "main()"
        assert client.get("/favicon.svg").text == "<svg/>"
        assert client.get("/api/missing").status_code == 404
        assert client.get("/chat.db").status_code == 404
