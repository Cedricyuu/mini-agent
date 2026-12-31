import asyncio
from dataclasses import replace

import pytest
from pydantic import ValidationError

from app.tools.base import ToolContext, ToolError
from app.tools.todo import (
    TodoAddArgs,
    TodoAddTool,
    TodoCompleteArgs,
    TodoCompleteTool,
    TodoListArgs,
    TodoListTool,
    TodoStore,
)


CONTEXT = ToolContext("alice", "weather", "request-1")


def run(tool, context=CONTEXT, **arguments):
    return asyncio.run(tool.execute(tool.args_model(**arguments), context))


def test_lifecycle_persists_and_status_filters_show_current_rows(tmp_path):
    database = tmp_path / "data" / "agent.sqlite"
    add = TodoAddTool(TodoStore(database))
    umbrella = run(add, title=" 带伞 ", due_date="2028-02-29")
    report = run(add, title="交周报")
    assert umbrella == {
        "id": 1, "title": "带伞", "due_date": "2028-02-29", "status": "pending"
    }
    assert report["due_date"] is None

    complete = TodoCompleteTool(TodoStore(database))
    done = run(complete, todo_id=umbrella["id"])
    assert done == umbrella | {"status": "completed"}
    assert run(complete, todo_id=umbrella["id"]) == done
    assert run(add, title="带伞", due_date="2028-02-29") == done

    listing = TodoListTool(TodoStore(database))
    assert run(listing) == run(listing, status=None) == {"todos": [report]}
    assert run(listing, status="completed") == {"todos": [done]}
    assert run(listing, status="all") == {"todos": [done, report]}


@pytest.mark.parametrize(
    "other",
    [replace(CONTEXT, session_id="weekly"), replace(CONTEXT, user_id="bob")],
)
def test_scope_is_checked_for_reads_and_writes(tmp_path, other):
    store = TodoStore(tmp_path / "todos.db")
    add, listing, complete = TodoAddTool(store), TodoListTool(store), TodoCompleteTool(store)
    item = run(add, title="交周报")
    assert run(listing, other, status="all") == {"todos": []}
    for target in (item["id"], 9999):
        with pytest.raises(ToolError) as exc:
            run(complete, other, todo_id=target)
        assert exc.value.code == "TODO_NOT_FOUND"
    other_item = run(add, other, title="交周报")
    assert other_item["id"] != item["id"]
    assert run(listing) == {"todos": [item]}
    assert run(listing, other) == {"todos": [other_item]}


def test_concurrent_retries_deduplicate_only_the_same_operation(tmp_path):
    store = TodoStore(tmp_path / "todos.db")
    add = TodoAddTool(store)

    async def concurrent_adds():
        return await asyncio.gather(*(
            add.execute(TodoAddArgs(title=title), CONTEXT)
            for title in [" 项目  评审 ", "项目 评审", "项目\t评审"]
        ))

    first, second, third = asyncio.run(concurrent_adds())
    assert first == second == third
    dated = run(add, title="项目 评审", due_date="2028-01-01")
    repeated = run(add, replace(CONTEXT, request_id="request-2"), title="项目 评审")
    assert run(TodoListTool(store)) == {"todos": [first, dated, repeated]}


@pytest.mark.parametrize(
    ("model", "arguments"),
    [
        (TodoAddArgs, {"title": " \t "}),
        (TodoAddArgs, {"title": "测试", "due_date": "2027-02-29"}),
        (TodoAddArgs, {"title": "测试", "due_date": "20280101"}),
        (TodoAddArgs, {"title": "测试", "user_id": "bob"}),
        (TodoListArgs, {"session_id": "weekly"}),
        (TodoListArgs, {"status": "ignored"}),
        (TodoCompleteArgs, {"todo_id": 0}),
        (TodoCompleteArgs, {"todo_id": True}),
        (TodoCompleteArgs, {"todo_id": 2**63}),
    ],
)
def test_rejects_invalid_or_host_only_arguments(model, arguments):
    with pytest.raises(ValidationError):
        model(**arguments)
