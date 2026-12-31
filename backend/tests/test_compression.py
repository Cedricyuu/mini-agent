import asyncio
import json

import pytest

from app.agent.compressor import SUMMARY_PROMPT, compress
from app.agent.context import ContextManager, estimate_tokens
from app.agent.models import FinalAnswer, ModelResponse, RunStatus, TokenUsage
from app.agent.runtime import AgentRuntime
from app.llm.base import ModelError
from app.llm.mock_client import MockLLMAdapter
from app.session.manager import SessionManager
from app.storage.sessions import SessionStore
from app.tools.calculator import CalculatorTool
from app.tools.registry import ToolRegistry


def answer(text):
    return ModelResponse(
        ({"type": "message", "content": [{"type": "output_text", "text": text}]},),
        usage=TokenUsage(20, 4),
    )


def calculate(expression):
    return ModelResponse(({
        "type": "function_call", "call_id": "calc", "name": "calculator",
        "arguments": json.dumps({"expression": expression}),
    },))


def manager(store, model, context):
    return SessionManager(store, AgentRuntime(model, context=context), ToolRegistry([CalculatorTool()]))


def test_rolling_summary_survives_restart_and_preserves_tool_followups(tmp_path):
    path = tmp_path / "summary.sqlite3"
    store = SessionStore(path)
    sid = store.create_session("alice").id
    config = ContextManager(recent_turns=1, summary_batch_turns=1, local_summary_tokens=0)
    first = MockLLMAdapter([answer("记住了"), calculate("128*32"), answer("算好了")])
    agent = manager(store, first, config)
    asyncio.run(agent.chat("alice", sid, "我叫小明，项目编号 A123"))
    asyncio.run(agent.chat("alice", sid, "128 乘以 32"))
    assert len(first.requests) == 3 and store.get_session("alice", sid).summary_until_seq == 0
    original = store.history("alice", sid)

    class FollowUp:
        async def generate(self, *, instructions, items, tools):
            if instructions.startswith(SUMMARY_PROMPT):
                assert not tools and len(items) == 1
                old = json.loads(items[0]["content"].split("\n", 1)[1])
                assert old[0]["content"] == "我叫小明，项目编号 A123"
                assert old[-1]["content"] == "记住了"
                return answer("小明的项目编号为 A123。")
            if items[-1].get("role") == "user":
                note, previous, call, output, reply, question = items
                assert note["role"] == "assistant" and "A123" in note["content"]
                assert "128" in previous["content"] and reply["content"] == "算好了"
                assert question["content"] == "再乘以 0.85"
                assert call["call_id"] == output["call_id"]
                value = json.loads(output["output"])["data"]["result"]
                return calculate(f"{value} * 0.85")
            return answer(str(json.loads(items[-1]["output"])["data"]["result"]))

    result = asyncio.run(manager(store, FollowUp(), config).chat("alice", sid, "再乘以 0.85"))
    assert result.decision == FinalAnswer("3481.6")
    assert result.step_count == 2 and result.usage == TokenUsage(40, 8)
    assert store.get_session("alice", sid).summary_until_seq == 2

    restored = SessionStore(path)
    second = MockLLMAdapter([answer("小明，项目 A123，上一笔计算为 4096。"), answer("小明，A123。")])
    restarted = manager(restored, second, config)
    result = asyncio.run(restarted.chat("alice", sid, "我的姓名和项目编号？", request_id="replay"))
    summary, normal = second.requests
    assert len(summary["items"]) == 2 and not summary["tools"]
    assert "小明的项目编号为 A123" in summary["items"][0]["content"]
    assert "4096" in summary["items"][1]["content"]
    assert "我叫小明" not in str(summary) and "3481.6" not in str(summary)
    assert "A123" in normal["items"][0]["content"] and "3481.6" in str(normal["items"])
    assert "A123" not in normal["instructions"]
    assert restored.get_session("alice", sid).summary_until_seq == 6
    assert restored.history("alice", sid)[:6] == original
    replay = asyncio.run(restarted.chat("alice", sid, "我的姓名和项目编号？", request_id="replay"))
    assert replay == result and len(second.requests) == 2
    other = restored.create_session("alice").id
    other_model = MockLLMAdapter([answer("不知道")])
    asyncio.run(manager(restored, other_model, config).chat("alice", other, "我叫什么？"))
    assert "A123" not in str(other_model.requests)


@pytest.mark.parametrize("failure", [
    ModelError("unavailable", retryable=True),
    ModelResponse((), status="incomplete"),
    answer(" "),
    answer("摘要过长" * 200),
    calculate("10*10"),
    ModelResponse(({"type": "message", "content": [{"type": "refusal", "refusal": "拒绝"}]},)),
])
def test_failed_summary_keeps_previous_checkpoint_and_retries_from_same_boundary(tmp_path, failure):
    store = SessionStore(tmp_path / "summary.sqlite3")
    sid = store.create_session("alice").id
    config = ContextManager(recent_turns=1, summary_batch_turns=1, summary_tokens=64, local_summary_tokens=0)
    model = MockLLMAdapter([
        answer("甲"), answer("乙"), answer("甲摘要"), answer("丙"), failure, answer("丁"),
        answer("更新后的摘要"), answer("戊"),
    ])
    agent = manager(store, model, config)
    for question in ("甲问题", "乙问题", "丙问题", "丁问题"):
        result = asyncio.run(agent.chat("alice", sid, question))
        assert result.status == RunStatus.COMPLETED
    assert result.decision.text == "丁"
    checkpoint = store.get_session("alice", sid)
    assert (checkpoint.summary, checkpoint.summary_until_seq) == ("甲摘要", 2)
    fallback = model.requests[-1]["items"]
    assert "甲摘要" in fallback[0]["content"]
    assert [i["content"] for i in fallback[1:]] == ["丙问题", "丙", "丁问题"]
    asyncio.run(agent.chat("alice", sid, "戊问题"))
    retry = str(model.requests[-2]["items"])
    assert "乙问题" in retry and "丙问题" in retry and "甲问题" not in retry
    assert store.get_session("alice", sid).summary_until_seq == 6


def test_summary_timeout_uses_latest_turn_and_leaves_time_for_main_decision():
    class SlowSummary:
        async def generate(self, *, instructions, items, tools):
            if instructions.startswith(SUMMARY_PROMPT):
                await asyncio.Event().wait()
            assert [item["content"] for item in items] == ["乙", "好", "丙"]
            return answer("完成")

    history = [{"role": role, "content": text} for text, role in
               [("甲", "user"), ("好", "assistant"), ("乙", "user"), ("好", "assistant")]]
    runtime = AgentRuntime(SlowSummary(), context=ContextManager(recent_turns=1, local_summary_tokens=0),
                           model_timeout=0.02)
    result = asyncio.run(runtime.run("丙", history=history))
    assert result.status == RunStatus.COMPLETED and result.step_count == 1


def test_overflow_before_six_turns_batches_only_the_oldest_contiguous_prefix():
    history = [
        [{"role": "user", "content": f"第{i}轮" + "学习 1234 " * 160},
         {"role": "assistant", "content": "好"}]
        for i in range(3)
    ]
    # Keep exactly the newest turn with room for a summary, independent of tokenizer.
    current = {"role": "user", "content": "继续"}
    budget = estimate_tokens("简洁", [*history[-1], current], ()) + 720
    assert estimate_tokens("简洁", [*history[-2], *history[-1], current], ()) > budget
    config = ContextManager(window_tokens=budget + 200, output_tokens=200, summary_tokens=150)
    model = MockLLMAdapter([answer("首轮摘要"), answer("合并摘要"), answer("完成")])
    runtime = AgentRuntime(model, context=config, instructions="简洁")
    saved = []

    async def save(text, count):
        saved.append((text, count))

    result = asyncio.run(runtime.run("继续", history=sum(history, []), save_summary=save))
    assert result.status == RunStatus.COMPLETED
    assert saved == [("合并摘要", 2)]
    first, second, normal = model.requests
    assert "第0轮" in str(first) and "第1轮" not in str(first)
    assert "第1轮" in str(second) and "首轮摘要" in str(second)
    assert "第2轮" in str(normal) and "第0轮" not in str(normal) and "合并摘要" in str(normal)
    assert result.usage == TokenUsage(60, 12)
    for request in model.requests:
        assert estimate_tokens(**request) <= config.input_limit


def long_turn():
    # Each line has independent data, so no numbered run may replace these rows.
    rows = "".join(f'货架 {n:04d} "数量{n % 7}" 🌨\n' for n in range(240))
    text = "开头\n" + rows + "请记住收货凭证为 KM-594。\n" + rows + "末行"
    return [{"role": "user", "content": text}, {"role": "assistant", "content": "结尾"}]


def test_split_turn_preserves_every_character_and_rolls_each_summary_forward():
    old = [long_turn()]
    model = MockLLMAdapter(answer(f"摘要{i}") for i in range(20))
    config = ContextManager(window_tokens=3700, output_tokens=100)
    result = asyncio.run(compress(model, config, "之前", old, 1))
    count = len(model.requests)
    assert count > 1
    assert result.covered_turns == 1 and result.text == f"摘要{count - 1}"
    assert result.usage == TokenUsage(20 * count, 4 * count)
    fragments = []
    for index, request in enumerate(model.requests):
        assert estimate_tokens(**request) <= config.input_limit and not request["tools"]
        previous, part = request["items"]
        assert previous["content"] == "旧摘要\n" + (f"摘要{index-1}" if index else "之前")
        assert part["role"] == "user" and part["content"].startswith("历史轮次片段")
        fragments.append(part["content"].split("\n", 1)[1])
    assert json.loads("".join(fragments)) == old[0]


def test_failed_fragment_never_commits_half_a_turn_or_loses_usage():
    model = MockLLMAdapter([answer("未完成的摘要"), answer(" " * 2)])
    config = ContextManager(window_tokens=3700, output_tokens=100)
    result = asyncio.run(compress(model, config, "旧内容", [long_turn()], 1))
    assert (result.text, result.covered_turns) == ("旧内容", 0)
    assert result.usage == TokenUsage(40, 8)


def test_call_budget_keeps_only_the_last_complete_checkpoint():
    model = MockLLMAdapter([answer("第一轮已处理"), answer("下一轮的一部分")])
    config = ContextManager(window_tokens=3700, output_tokens=100, max_summary_calls=2)
    turns = [[{"role": "user", "content": "第一轮"}], long_turn()]
    result = asyncio.run(compress(model, config, "", turns, 1))
    assert (result.text, result.covered_turns) == ("第一轮已处理", 1)
    assert (result.requests, result.fragments, result.error) == (2, 1, "call_limit")
    assert result.usage == TokenUsage(40, 8)
    # No request with only the old note if there isn't room for even one character.
    tiny = ContextManager(window_tokens=133, output_tokens=100)
    no_room = asyncio.run(compress(model, tiny, "旧摘要", turns, 1))
    assert no_room.error == "input_limit" and not no_room.requests and len(model.requests) == 2


def test_growth_of_summary_evicts_another_turn_and_persists_both_updates(tmp_path):
    store = SessionStore(tmp_path / "rebuild.db")
    sid = store.create_session("alice").id
    prompts = [f"第{i}组编号为 G-{i}。" + "已有资料 " * 200 for i in range(3)]
    prompts[0] = "第0组编号为 G-0。"
    recent = [{"role": role, "content": content} for q in prompts[1:]
              for role, content in [("user", q), ("assistant", "已保存")]]
    budget = estimate_tokens("", [*recent, {"role": "user", "content": "回顾"}], ()) + 180
    config = ContextManager(window_tokens=budget+100, output_tokens=100, recent_turns=2,
                            local_summary_tokens=0)
    model = MockLLMAdapter([answer("已保存") for _ in prompts] + [
        answer("第一批内容 " * 70), answer("合并后的摘要"), answer("成功"),
    ])
    agent = SessionManager(store, AgentRuntime(model, instructions="", context=config), ToolRegistry([]))
    for q in prompts:
        asyncio.run(agent.chat("alice", sid, q))
    result = asyncio.run(agent.chat("alice", sid, "回顾", request_id="last"))
    assert result.decision == FinalAnswer("成功")
    assert result.usage == TokenUsage(60, 12)
    state = store.get_session("alice", sid)
    assert state.summary_until_seq == 4 and state.summary == "合并后的摘要"
    assert json.loads(state.memory_json) == {"第0组编号": "G-0", "第1组编号": "G-1"}
    run = store.get_run_by_request("alice", sid, "last")
    events = store.traces("alice", run["id"])
    assert [e["details"]["covered_turns"] for e in events
            if e["event_type"] == "CONTEXT_COMPRESSED"] == [1, 1]
    assert events[3]["details"]["uncovered_turns"] == 0
    assert prompts[-1] in str(model.requests[-1]) and prompts[-2] not in str(model.requests[-1])


def test_tool_continuation_compresses_newly_evicted_history_before_decision():
    tools = ToolRegistry([CalculatorTool()]).specs()
    history = [{"role": role, "content": content} for i in range(2)
               for role, content in [("user", f"第{i}轮" + "参考资料 " * 300), ("assistant", "已读")]]
    question = {"role": "user", "content": "计算"}
    limit = estimate_tokens("", [*history, question], tools) + 10
    ctx = ContextManager(window_tokens=limit+100, output_tokens=100)
    model = MockLLMAdapter([calculate("7*3"), answer("第一轮摘要"), answer("21")])
    events = []

    async def trace(event):
        events.append(event)

    async def run_tool(call):
        return {"success": True, "data": {"result": 21}}

    result = asyncio.run(AgentRuntime(model, instructions="", context=ctx).run(
        "计算", history=history, tools=tools, execute_tool=run_tool, trace=trace,
    ))
    assert result.step_count == 2 and result.decision == FinalAnswer("21")
    assert "第0轮" in str(model.requests[1]) and not model.requests[1]["tools"]
    note, recent, reply, current, call, output = model.requests[2]["items"]
    assert "第一轮摘要" in note["content"] and [recent, reply] == history[2:]
    assert current == question and call["call_id"] == output["call_id"]
    assert [e.details["uncovered_turns"] for e in events if e.event_type == "CONTEXT_BUILT"] == [0, 0]
    assert all(estimate_tokens(**req) <= limit for req in model.requests)


def test_fragment_failure_allows_temporary_exact_fields_without_advancing_the_cursor(tmp_path):
    store = SessionStore(tmp_path / "fallback.db")
    sid = store.create_session("alice").id
    # A previously accepted message from a larger context. No raw turn fits the new budget.
    asyncio.run(manager(store, MockLLMAdapter([answer("已登记")]), ContextManager(
        window_tokens=50_000,
    )).chat("alice", sid, long_turn()[0]["content"]))
    model = MockLLMAdapter([answer("部分摘要"), answer("KM-594")])
    config = ContextManager(window_tokens=3700, output_tokens=100, max_summary_calls=1)
    agent = SessionManager(store, AgentRuntime(model, context=config, instructions=""), ToolRegistry([]))
    result = asyncio.run(agent.chat("alice", sid, "凭证？", request_id="second"))
    assert result.status == RunStatus.COMPLETED and len(model.requests) == 2
    assert "KM-594" in str(model.requests[1]) and "部分摘要" not in str(model.requests[1])
    state = store.get_session("alice", sid)
    assert state.summary_until_seq == 0 and not state.memory_json
    run = store.get_run_by_request("alice", sid, "second")
    events = store.traces("alice", run["id"])
    assert events[1]["status"] == "failed" and events[1]["details"]["error"] == "call_limit"
    assert events[2]["details"]["uncovered_turns"] == 1
    assert events[2]["details"]["memory_fields"] >= 1
