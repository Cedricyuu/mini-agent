"""Deterministic keyword search over a small, local demonstration knowledge base."""

import json
import re
import unicodedata
from pathlib import Path

from pydantic import Field

from app.tools.base import Tool, ToolArgs, ToolContext

_DATA = Path(__file__).resolve().parents[2] / "data" / "knowledge_base.json"


class SearchArgs(ToolArgs):
    query: str = Field(min_length=1, max_length=200, description="公司制度、模板或项目关键词")
    top_k: int | None = Field(default=None, ge=1, le=5, description="最多返回几条，null 取 3 条")


def _terms(text: str) -> set[str]:
    """Match pairs of adjacent Chinese characters and whole Latin words."""
    tokens = re.findall(r"[\u4e00-\u9fff]+|[a-z0-9]+", unicodedata.normalize("NFKC", text).casefold())
    terms = set()
    for token in tokens:
        if token.isascii() or len(token) == 1:
            terms.add(token)
        else:
            terms.update(token[i : i + 2] for i in range(len(token) - 1))
    return terms


class SearchTool(Tool[SearchArgs]):
    name = "search"
    description = "搜索本地模拟公司知识库，返回相关制度、周报模板或项目资料及来源。回答时注明模拟来源。"
    args_model = SearchArgs

    def __init__(self) -> None:
        self._documents = json.loads(_DATA.read_text(encoding="utf-8"))

    async def execute(self, args: SearchArgs, context: ToolContext) -> dict:
        terms = _terms(args.query)
        ranked = []
        for doc in self._documents:
            score = 3 * len(terms & _terms(doc["title"])) + len(terms & _terms(doc["content"]))
            if score:
                ranked.append((score, doc))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        results = [dict(doc) for _, doc in ranked[: args.top_k or 3]]
        return {"mock": True, "results": results}
