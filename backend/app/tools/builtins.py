"""Default tool set. The caller owns the weather HTTP client."""

from pathlib import Path

import httpx

from app.tools.base import Tool
from app.tools.calculator import CalculatorTool
from app.tools.registry import ToolRegistry
from app.tools.search import SearchTool
from app.tools.todo import TodoAddTool, TodoCompleteTool, TodoListTool, TodoStore
from app.tools.weather import WeatherTool


def create_registry(
    client: httpx.AsyncClient, db_path: Path, *, weather: Tool | None = None
) -> ToolRegistry:
    store = TodoStore(db_path)
    return ToolRegistry([
        CalculatorTool(),
        SearchTool(),
        weather if weather is not None else WeatherTool(client),
        TodoAddTool(store),
        TodoListTool(store),
        TodoCompleteTool(store),
    ])
