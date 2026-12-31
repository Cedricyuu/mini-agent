import pytest

from app.agent.models import FinalAnswer, ModelResponse, ToolCall
from app.agent.parser import InvalidModelOutput, parse_output


CALL = {
    "type": "function_call",
    "name": "weather",
    "call_id": "call_1",
    "arguments": '{"city":"北京"}',
}
SUMMARY = {
    "type": "reasoning",
    "summary": [
        {"type": "summary_text", "text": "查询天气"},
        {"type": "summary_text", "text": "核对城市"},
    ],
    "encrypted_content": "opaque",
}
REFUSAL = {"type": "message", "content": [{"type": "refusal", "refusal": "无法处理"}]}


def message(*parts: str) -> dict:
    return {"type": "message", "content": [{"type": "output_text", "text": p} for p in parts]}


def test_final_answer_preserves_text_and_extracts_only_summary():
    progress = message("查询中") | {"phase": "commentary"}
    output = (SUMMARY, progress, message("北京", "\n", "有雨。"))
    decision = parse_output(ModelResponse(output=output))
    assert decision == FinalAnswer(text="北京\n有雨。", reasoning_summary="查询天气\n核对城市")


def test_function_call_takes_priority_over_introductory_text():
    decision = parse_output(ModelResponse(output=(SUMMARY, message("我来查一下。"), CALL)))
    assert decision == ToolCall(
        name="weather",
        arguments={"city": "北京"},
        call_id="call_1",
        reasoning_summary="查询天气\n核对城市",
    )


def test_refusal_is_a_terminal_answer():
    decision = parse_output(ModelResponse(output=(REFUSAL,)))
    assert decision == FinalAnswer(text="无法处理", is_refusal=True)


@pytest.mark.parametrize(
    "arguments",
    [
        None,
        {},
        "null",
        "[]",
        '{"city": "sensitive",',
        '{"x": {"city": "sensitive", "city": "new"}}',
        '{"x": [NaN]}',
        '{"x": Infinity}',
        '{"x": -Infinity}',
        '{"x": 1e999}',
    ],
)
def test_rejects_invalid_arguments_without_echoing_input(arguments):
    with pytest.raises(InvalidModelOutput) as exc:
        parse_output(ModelResponse(output=(CALL | {"arguments": arguments},)))
    assert "sensitive" not in str(exc.value)


@pytest.mark.parametrize(
    "output",
    [
        (),
        (SUMMARY,),
        (message("  "),),
        (message("继续查询") | {"phase": "commentary"},),
        (message("未完成") | {"status": "incomplete"},),
        ({"type": "message", "content": [None]},),
        ({"type": "unknown"},),
        (CALL | {"name": " "},),
        (CALL | {"call_id": None},),
        (CALL | {"status": "in_progress"},),
        (CALL, CALL | {"call_id": "call_2"}),
        (REFUSAL, CALL),
    ],
)
def test_rejects_ambiguous_or_malformed_output(output):
    with pytest.raises(InvalidModelOutput):
        parse_output(ModelResponse(output=output))


def test_incomplete_response_never_triggers_a_tool():
    with pytest.raises(InvalidModelOutput):
        parse_output(ModelResponse(output=(CALL,), status="incomplete"))
