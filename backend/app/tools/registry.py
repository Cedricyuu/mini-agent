"""Map model-visible function names to validated, locally configured tools."""

import math
import re
from collections.abc import Iterable
from copy import deepcopy
from inspect import iscoroutinefunction
from typing import Any

from app.agent.models import ToolSpec
from app.tools.base import Tool, ToolArgs


def _strict_schema(schema: dict[str, Any]) -> None:
    """Require all keys on the wire, retaining Pydantic's nullable value types."""
    schema.pop("default", None)
    schema.pop("title", None)
    if schema.get("type") == "object":
        if schema.get("additionalProperties") is not False:
            raise ValueError("Tool arguments must forbid extra properties")
        schema["required"] = list(schema["properties"])
    for key in ("properties", "$defs"):
        for child in schema.get(key, {}).values():
            _strict_schema(child)
    for child in schema.get("anyOf", []):
        _strict_schema(child)
    if "items" in schema:
        _strict_schema(schema["items"])


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        self._specs: dict[str, ToolSpec] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if not isinstance(tool, Tool) or not iscoroutinefunction(tool.execute):
            raise ValueError("A tool must provide an async execute method")
        name = getattr(tool, "name", None)
        description = getattr(tool, "description", None)
        args_model = getattr(tool, "args_model", None)
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
            raise ValueError("Invalid tool name")
        if not isinstance(description, str) or not description.strip():
            raise ValueError("Empty tool description")
        if name in self._tools:
            raise ValueError(f"Duplicate tool name: {name}")
        if not math.isfinite(tool.timeout_seconds) or tool.timeout_seconds <= 0:
            raise ValueError("Tool timeout must be finite and positive")
        if not isinstance(args_model, type) or not issubclass(args_model, ToolArgs):
            raise ValueError("Tool arguments must inherit from ToolArgs")
        schema = args_model.model_json_schema()
        if {"user_id", "session_id", "request_id"} & schema["properties"].keys():
            raise ValueError("Execution identity cannot be a tool argument")
        _strict_schema(schema)
        self._tools[name] = tool
        self._specs[name] = ToolSpec(name, description, schema)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(deepcopy(spec) for spec in self._specs.values())
