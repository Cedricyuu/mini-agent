import asyncio

import pytest
from pydantic import ValidationError

from app.tools.base import ToolContext
from app.tools.search import SearchArgs, SearchTool


def search(query, **kwargs):
    args = SearchArgs(query=query, **kwargs)
    return asyncio.run(SearchTool().execute(args, ToolContext("user", "session", "request")))


def test_chinese_query_returns_allowance_and_mock_source():
    result = search("查一下公司的出差补贴标准", top_k=1)
    assert result["mock"] is True
    (hit,) = result["results"]
    assert hit["title"] == "出差补贴标准"
    assert "每人每天 200 元" in hit["content"]
    assert "模拟知识库" in hit["source"]


def test_relevance_and_result_limits():
    hits = search("报销制度", top_k=None)["results"]
    assert len(hits) == 3
    assert hits[0]["title"] == "费用报销制度"
    assert search("报销制度", top_k=2)["results"] == hits[:2]
    assert search("周报 模板")["results"][0]["title"] == "周报模板"


def test_case_insensitive_and_empty_results():
    assert search("ALPHA")["results"][0]["title"] == "Alpha 项目介绍"
    assert search("火星火山分布")["results"] == []


@pytest.mark.parametrize("values", [{"query": "  "}, {"top_k": 0}, {"top_k": 6}, {"top_k": "2"}])
def test_invalid_search_parameters(values):
    with pytest.raises(ValidationError):
        SearchArgs.model_validate({"query": "周报"} | values)
