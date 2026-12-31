"""Small arithmetic grammar. Only numeric literals and selected AST nodes are read."""

import ast
import operator
import re
from decimal import Decimal, localcontext

from pydantic import Field

from app.tools.base import Tool, ToolArgs, ToolContext, ToolError


class CalculatorArgs(ToolArgs):
    expression: str = Field(min_length=1, max_length=256, description="算式，例如 200 × 15%")


_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_PERCENT = re.compile(r"(?<![\d.])(\d+(?:\.\d*)?|\.\d+)\s*%(?=\s*(?:[+\-*/)]|$))")
_TRANSLATION = str.maketrans("×÷（）％", "*/()%")
_MAX_DEPTH = 24


def _invalid() -> ToolError:
    return ToolError("INVALID_EXPRESSION", "仅支持十进制数字、四则运算、括号和数字后的百分号。")


def _evaluate(node: ast.expr, source: str, depth: int = 0) -> Decimal:
    if depth > _MAX_DEPTH:
        raise ToolError("INVALID_EXPRESSION", "算式过于复杂，请拆分后再计算。")
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        # Use the original decimal digits, not the parser's rounded binary float.
        value = Decimal(ast.get_source_segment(source, node))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand, source, depth + 1)
        if isinstance(node.op, ast.USub):
            value = -value
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left = _evaluate(node.left, source, depth + 1)
        right = _evaluate(node.right, source, depth + 1)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ToolError("DIVISION_BY_ZERO", "除数不能为零。")
        value = _BINARY[type(node.op)](left, right)
    else:
        raise _invalid()
    if value and not Decimal("1e-30") <= value.copy_abs() <= Decimal("1e30"):
        raise ToolError("NUMBER_OUT_OF_RANGE", "非零数值的绝对值须在 10⁻³⁰ 到 10³⁰ 之间。")
    return value


class CalculatorTool(Tool[CalculatorArgs]):
    name = "calculator"
    description = "计算四则运算、括号、小数和百分数。15% 等于 0.15，不支持取模或乘方。"
    args_model = CalculatorArgs

    async def execute(self, args: CalculatorArgs, context: ToolContext) -> dict:
        source = args.expression.translate(_TRANSLATION)
        source = _PERCENT.sub(r"(\1/100)", source)
        if not re.fullmatch(r"[0-9.+\-*/() \t]+", source):
            raise _invalid()
        level = 0
        for char in source:
            level += (char == "(") - (char == ")")
            if level > _MAX_DEPTH:
                raise ToolError("INVALID_EXPRESSION", "括号嵌套过深。")
        try:
            tree = ast.parse(source, mode="eval")
        except (SyntaxError, RecursionError):
            raise _invalid() from None
        with localcontext() as precision:
            precision.prec = 64
            value = _evaluate(tree.body, source)
        return {"result": int(value) if value == value.to_integral_value() else float(value)}
