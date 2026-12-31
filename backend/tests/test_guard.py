from dataclasses import replace

import pytest

from app.agent.guard import LoopGuard
from app.agent.models import ToolCall


CALL = ToolCall("search", {"query": "周报", "top_k": 2}, "first")
RESULT = {"success": True, "data": {"items": [1, 2], "duration_ms": 5}}


def test_third_equivalent_observation_stops_this_run_only():
    guard = LoopGuard()
    assert not guard.observe(CALL, RESULT)
    next_call = replace(CALL, arguments={"top_k": 2, "query": "周报"}, call_id="second")
    assert not guard.observe(next_call, RESULT | {"call_id": "second", "duration_ms": 3})
    reordered = {"data": {"duration_ms": 5, "items": [1, 2]}, "success": True}
    assert guard.observe(replace(CALL, call_id="third"), reordered)
    assert not LoopGuard().observe(CALL, RESULT)


@pytest.mark.parametrize(
    ("call", "result"),
    [
        (replace(CALL, name="other"), RESULT),
        (replace(CALL, arguments={"query": "出差"}), RESULT),
        (CALL, RESULT | {"data": {"items": [1, 2], "duration_ms": 6}}),
        (CALL, RESULT | {"data": {"items": [2, 1], "duration_ms": 5}}),
        (CALL, {"success": False, "error_code": "TIMEOUT"}),
    ],
)
def test_change_resets_streak(call, result):
    guard = LoopGuard(max_repeats=2)
    assert not guard.observe(CALL, RESULT)
    assert not guard.observe(call, result)
    assert not guard.observe(CALL, RESULT)
    assert guard.observe(CALL, RESULT)


def test_repeated_errors_count_only_if_the_error_is_unchanged():
    guard = LoopGuard(max_repeats=2)
    error = {"success": False, "error_code": "INVALID_ARGUMENTS", "error_message": "缺少参数"}
    assert not guard.observe(CALL, error)
    error["error_message"] = "类型错误"
    assert not guard.observe(CALL, error)
    assert guard.observe(CALL, error | {"call_id": "next"})


@pytest.mark.parametrize("limit", [1, 0, -1, 2.5, True])
def test_invalid_repeat_limit(limit):
    with pytest.raises(ValueError, match="max_repeats"):
        LoopGuard(limit)
