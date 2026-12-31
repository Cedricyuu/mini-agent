"""Check what survives local packing, including the actual model request boundaries."""

import asyncio
import json
from copy import deepcopy

import pytest

from app.agent.compact import local_note, pack_turn
from app.agent.compressor import SUMMARY_PROMPT, compress
from app.agent.context import ContextManager, estimate_tokens, item_tokens, tokens
from app.agent.models import FinalAnswer, ModelResponse, TokenUsage
from app.agent.runtime import AgentRuntime
from app.llm.mock_client import MockLLMAdapter
from app.session.manager import SessionManager
from app.storage.sessions import SessionStore
from app.tools.registry import ToolRegistry


def turn(question, reply="已记录"):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]


def answer(text):
    return ModelResponse(({"type": "message", "content": [{"type": "output_text", "text": text}]},),
                         usage=TokenUsage(31, 5))


def expand(content):
    """Independent round-trip oracle. Never expand model-provided data in production."""
    if isinstance(content, str):
        return content
    lines = []
    for block in content["逐行"]:
        if isinstance(block, str):
            lines.append(block)
        elif "重复行" in block:
            lines.extend([block["重复行"]] * block["行数"])
        else:
            start, end = block["连续编号"]
            assert int(end) - int(start) + 1 == block["行数"]
            lines.extend(block["前缀"] + str(i).zfill(len(start)) + block["后缀"]
                         for i in range(int(start), int(end) + 1))
    return "\n".join(lines)


@pytest.mark.parametrize("separator", ["\n", "\r\n"])
def test_pack_preserves_every_line_across_exceptions_resets_duplicates_and_padding(separator):
    rows = [f'  货架 {n:03} "验收" 18件 🌨' for n in range(950, 1200)]
    rows[11] = "收货凭证为 KM-594。"
    rows[24] = rows[24].replace("18件", "17件")
    rows[42] = rows[41]
    rows[114] = rows[114].replace("1064", "01064")
    rows[160:170] = ["重复内容和标点！"] * 10
    text = separator.join(["", "首行", *rows, "", *rows[:20], "末尾", ""])
    source = turn(text)
    original = deepcopy(source)
    packed = pack_turn(source)
    assert source == original and packed.folded_lines > 200
    assert "KM-594" in packed.text and "17件" in packed.text and "01064" in packed.text
    assert expand(json.loads(packed.text)[0]["content"]) == text
    raw = json.dumps(source, ensure_ascii=False, separators=(",", ":"))
    assert packed.cost < item_tokens({"role": "user", "content": "历史轮次\n" + raw}) // 2


@pytest.mark.parametrize("lines", [
    [f"第{i}架有 {i % 5} 件" for i in range(80)],
    [f"任务 {i}" for i in range(90, 0, -1)],
    [str(i * 2) for i in range(80)],
    ["x"] * 5,
    ["9" * 300 + str(i) for i in range(25)],
])
def test_no_guesses_or_larger_encodings_for_ineligible_inputs(lines):
    original = turn("\n".join(lines))
    packed = pack_turn(original)
    assert not packed.folded_lines and packed.items == original


def test_repetitive_messages_are_bounded_and_interleaved_facts_can_be_recovered():
    first = "\n".join(f"单据 {n:04} 已核对。" for n in range(1, 661))
    other = "\n".join(f"单据 {n:04} 已核对。" for n in range(661, 1321))
    text = f"项目代号为 VR-826。\n{first}\n收货凭证为 KM-594。\n{other}\n预算为 68293 元。"
    source = turn(text)
    config = ContextManager(local_summary_tokens=800)
    model = MockLLMAdapter([])
    result = asyncio.run(compress(model, config, "", [source], 3))
    assert not model.requests and result.usage == TokenUsage() and result.requests == 0
    assert result.covered_turns == 1 and result.folded_lines == 1320
    assert tokens(result.text) < tokens(text) // 20
    assert expand(json.loads(result.text)["用户"]) == text


def test_one_summary_model_call_for_packed_history_above_local_limit():
    text = "\n".join(f"单据 {n:04} 已核对。" for n in range(1, 1334))
    model = MockLLMAdapter([answer("清单 0001 到 1333，全部已核对。")])
    context = ContextManager(local_summary_tokens=16)
    result = asyncio.run(compress(model, context, "旧记录", [turn("继续"), turn(text)], 3))
    request, = model.requests
    assert result.requests == 1 and result.fragments == 0 and result.folded_lines == 1333
    assert result.covered_turns == 2 and result.usage == TokenUsage(31, 5)
    assert request["instructions"].startswith(SUMMARY_PROMPT) and not request["tools"]
    assert estimate_tokens(**request) < context.input_limit // 10
    previous, first, last = request["items"]
    assert previous["content"] == "旧摘要\n旧记录" and "继续" in first["content"]
    assert expand(json.loads(last["content"].split("\n", 1)[1])[0]["content"]) == text


def test_local_limit_includes_prior_summary_and_tool_turns_always_use_the_model():
    previous = "历史偏好保留原文。"
    two = [pack_turn(turn("我叫小周。")), pack_turn(turn("请记住楼层为 12。"))]
    candidate = local_note(previous, two, 1500)
    assert candidate.startswith(previous + "\n")
    assert local_note(previous, two, tokens(candidate)) == candidate
    assert local_note(previous, two, tokens(candidate)-1) is None
    records = "\n".join(f"第{i}行" for i in range(1000))
    tool_turn = turn("查询")
    tool_turn[1:1] = [
        {"type": "function_call", "name": "search", "call_id": "x", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "x", "output": records},
    ]
    prepared = pack_turn(tool_turn)
    assert not prepared.folded_lines and prepared.items == tool_turn
    assert local_note("", [prepared], 100_000) is None


def test_local_note_must_fit_next_request_alongside_latest_turn_and_pinned_fields():
    earlier = turn("资料 " * 35)
    latest = turn("现场记录 " * 500)
    current = {"role": "user", "content": "继续"}
    memory = {"对接人": "陆宁"}
    normal = ContextManager(local_summary_tokens=512)
    small = normal.build("", (), [latest], [current], "摘要", memory)
    cfg = ContextManager(window_tokens=small.input_tokens+100, output_tokens=100,
                         local_summary_tokens=512, recent_turns=1)
    assert local_note("", [pack_turn(earlier)], 512)
    model = MockLLMAdapter([answer("摘要"), answer("完成")])
    result = asyncio.run(AgentRuntime(model, instructions="", context=cfg).run(
        "继续", history=earlier+latest, memory=memory,
    ))
    assert result.decision == FinalAnswer("完成") and len(model.requests) == 2
    assert model.requests[0]["instructions"].startswith(SUMMARY_PROMPT)
    assert model.requests[1]["items"] == small.items
    assert all(estimate_tokens(**r) <= cfg.input_limit for r in model.requests)


def test_local_checkpoint_is_durable_accounted_and_private(tmp_path):
    store = SessionStore(tmp_path / "local.db")
    sid = store.create_session("alice").id
    model = MockLLMAdapter([answer("已登记"), answer("收到"), answer("KF-781")])
    ctx = ContextManager(recent_turns=1, summary_batch_turns=1)
    agent = SessionManager(store, AgentRuntime(model, context=ctx), ToolRegistry([]))
    for i, q in enumerate(["请记住项目代号为 KF-781。", "无关消息", "代号是什么？"]):
        result = asyncio.run(agent.chat("alice", sid, q, request_id=str(i)))
    assert result.usage == TokenUsage(31, 5) and result.step_count == 1
    assert len(model.requests) == 3
    state = SessionStore(store.path).get_session("alice", sid)
    assert state.summary_until_seq == 2 and "KF-781" in state.summary
    assert "KF-781" in model.requests[-1]["items"][0]["content"]
    run = store.get_run_by_request("alice", sid, "2")
    events = store.traces("alice", run["id"])
    detail = events[1]["details"]
    assert detail["method"] == "local" and detail["covered_turns"] == 1
    assert detail["requests"] == detail["input_tokens"] == detail["output_tokens"] == 0
    assert run["input_tokens"] == 31 and "KF-781" not in str(events)
    assert asyncio.run(agent.chat("alice", sid, q, request_id="2")) == result
    assert len(model.requests) == 3


def test_reject_a_local_note_that_would_hide_a_newly_extracted_field():
    earlier = turn("请记住项目编号为 KF-781。" + "已归档。" * 25)
    # Leave room for the separate summary prompt while filling the main request.
    latest = turn("保留近期原文。" * 100)
    current = [{"role": "user", "content": "项目编号？"}]
    local = local_note("", [pack_turn(earlier)], 512)
    assert local
    room = ContextManager().build("", (), [latest], current, local).input_tokens
    config = ContextManager(window_tokens=room + 100, output_tokens=100, recent_turns=1)
    fields = {"项目编号": "KF-781"}
    tight = config.build("", (), [latest], current, local, fields)
    assert tight.has_summary and not tight.omitted_turns and not tight.memory_fields
    compact = config.build("", (), [latest], current, "已归档", fields)
    assert compact.memory_fields == 1
    model = MockLLMAdapter([answer("已归档"), answer("KF-781")])
    result = asyncio.run(AgentRuntime(model, context=config, instructions="").run(
        current[0]["content"], history=earlier + latest,
    ))
    assert result.decision == FinalAnswer("KF-781")
    summary, decision = model.requests
    assert summary["instructions"].startswith(SUMMARY_PROMPT)
    assert decision["items"] == compact.items


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_reject_invalid_local_limits(value):
    with pytest.raises(ValueError):
        ContextManager(local_summary_tokens=value)
