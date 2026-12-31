import asyncio

import pytest
from pydantic import ValidationError

from app.tools.base import ToolContext, ToolError
from app.tools.calculator import CalculatorArgs, CalculatorTool


def calculate(expression):
    args = CalculatorArgs(expression=expression)
    return asyncio.run(CalculatorTool().execute(args, ToolContext("user", "session", "request")))


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("123 × 456", 56088),
        ("(-3 + 4) * +2 - 8 / 2", -2),
        ("（128 + 32）÷ 2", 80),
        ("0.1 + 0.2", 0.3),
        ("200 × 15%", 30),
        ("1 / 12.5％", 8),
    ],
)
def test_arithmetic(expression, expected):
    assert calculate(expression) == {"result": expected}


@pytest.mark.parametrize(
    ("expression", "error"),
    [
        ("3 / (1 - 1)", "DIVISION_BY_ZERO"),
        ("__import__('os')", "INVALID_EXPRESSION"),
        ("1 ** 9999999", "INVALID_EXPRESSION"),
        ("42 // 2", "INVALID_EXPRESSION"),
        ("5 % 3", "INVALID_EXPRESSION"),
        ("1 +", "INVALID_EXPRESSION"),
        ("(" * 25 + "1" + ")" * 25, "INVALID_EXPRESSION"),
        ("-" * 30 + "1", "INVALID_EXPRESSION"),
        ("9" * 32, "NUMBER_OUT_OF_RANGE"),
    ],
)
def test_rejects_invalid_or_unsafe_operations(expression, error):
    with pytest.raises(ToolError) as caught:
        calculate(expression)
    assert caught.value.code == error


def test_limits_input_before_parsing():
    with pytest.raises(ValidationError):
        calculate("1" * 257)
