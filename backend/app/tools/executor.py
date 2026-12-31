"""Validate and dispatch calls for a single run."""

import asyncio
import json
import logging
from time import perf_counter
from typing import Any

from pydantic import ValidationError

from app.agent.models import ToolCall
from app.tools.base import Tool, ToolContext, ToolError
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class ToolExecutor:
    def __init__(self, registry: ToolRegistry, context: ToolContext) -> None:
        self.registry = registry
        self.context = context

    async def execute(self, call: ToolCall) -> dict[str, Any]:
        start = perf_counter()
        tool = self.registry.get(call.name)
        data = code = message = None
        try:
            if tool is None:
                raise ToolError("UNKNOWN_TOOL", "工具未注册，请从可用工具中选择。")
            async with asyncio.timeout(tool.timeout_seconds):
                data = await self._invoke(tool, call)
        except ToolError as exc:
            code, message = exc.code, str(exc)
        except TimeoutError:
            code, message = "TOOL_TIMEOUT", "工具执行超时。"
        except Exception:
            code, message = "TOOL_ERROR", "工具执行异常，未能获取有效结果。"

        if code in ("TOOL_TIMEOUT", "TOOL_ERROR") and tool and tool.side_effect:
            message += "写入状态未知，请先查询当前状态，不要直接重复写入。"
        duration_ms = round((perf_counter() - start) * 1000, 2)
        logger.info(
            "tool=%s call_id=%r status=%s duration_ms=%s",
            tool.name if tool else "unknown", call.call_id, code or "ok", duration_ms,
        )
        return {
            "success": code is None,
            "data": data,
            "error_code": code,
            "error_message": message,
            "duration_ms": duration_ms,
            "call_id": call.call_id,
        }

    async def _invoke(self, tool: Tool, call: ToolCall) -> dict[str, Any]:
        try:
            args = tool.args_model.model_validate(call.arguments)
        except ValidationError as exc:
            error = exc.errors(include_input=False, include_context=False)[0]
            field = next(iter(error["loc"]), None)
            if field not in tool.args_model.model_fields:
                field = "未知字段"
            raise ToolError(
                "INVALID_ARGUMENTS", f"参数 {field} 不符合要求（{error['type']}），请按工具定义修正。"
            ) from None

        # Writes deduplicate in the storage transaction using context.request_id.
        # Replaying a cached result here could hide a later state change.
        result = await tool.execute(args, self.context)
        if not isinstance(result, dict):
            raise TypeError("Tool results must be objects")
        json.dumps(result, allow_nan=False)
        return result
