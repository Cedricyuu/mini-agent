"""SQLite-backed todo tools scoped by the caller's user and session."""

import asyncio
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator

from app.tools.base import Tool, ToolArgs, ToolContext, ToolError


class TodoAddArgs(ToolArgs):
    title: str = Field(min_length=1, max_length=200, description="待办内容")
    due_date: str | None = Field(default=None, description="截止日期 YYYY-MM-DD，未指定则为 null")

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str) -> str:
        return " ".join(value.split())

    @field_validator("due_date")
    @classmethod
    def validate_date(cls, value: str | None) -> str | None:
        if value is not None and date.fromisoformat(value).isoformat() != value:
            raise ValueError("截止日期须为 YYYY-MM-DD")
        return value


class TodoListArgs(ToolArgs):
    status: Literal["pending", "completed", "all"] | None = Field(
        default=None, description="pending 待完成（默认），completed 已完成，all 全部"
    )


class TodoCompleteArgs(ToolArgs):
    todo_id: int = Field(gt=0, le=2**63 - 1, description="待办列表中要完成的条目 ID")


class TodoStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS todos (
                    id INTEGER PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    operation_key TEXT NOT NULL,
                    title TEXT NOT NULL,
                    due_date TEXT,
                    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending', 'completed')),
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    UNIQUE(user_id, session_id, operation_key)
                )
            """)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        try:
            with closing(sqlite3.connect(self.db_path, timeout=2)) as db, db:
                db.row_factory = sqlite3.Row
                yield db
        except sqlite3.Error as exc:
            raise ToolError("TODO_STORE_ERROR", "暂时无法访问待办数据。") from exc

    def add(self, args: TodoAddArgs, context: ToolContext) -> dict:
        # A retry can have a different model call ID. Use the original request instead.
        key = json.dumps([context.request_id, args.title, args.due_date], ensure_ascii=False)
        scope = (context.user_id, context.session_id, key)
        with self._connect() as db:
            db.execute(
                """INSERT INTO todos (user_id, session_id, operation_key, title, due_date, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(user_id, session_id, operation_key) DO NOTHING""",
                (*scope, args.title, args.due_date, context.now.isoformat()),
            )
            row = db.execute(
                """SELECT id, title, due_date, status FROM todos
                   WHERE user_id = ? AND session_id = ? AND operation_key = ?""",
                scope,
            ).fetchone()
            return dict(row)

    def list_todos(self, args: TodoListArgs, context: ToolContext) -> dict:
        status = args.status or "pending"
        with self._connect() as db:
            rows = db.execute(
                """SELECT id, title, due_date, status FROM todos
                   WHERE user_id = ? AND session_id = ? AND (? = 'all' OR status = ?)
                   ORDER BY id""",
                (context.user_id, context.session_id, status, status),
            )
            return {"todos": [dict(row) for row in rows]}

    def complete(self, args: TodoCompleteArgs, context: ToolContext) -> dict:
        scope = (context.user_id, context.session_id, args.todo_id)
        with self._connect() as db:
            db.execute(
                """UPDATE todos SET status = 'completed', completed_at = ?
                   WHERE user_id = ? AND session_id = ? AND id = ? AND status = 'pending'""",
                (context.now.isoformat(), *scope),
            )
            row = db.execute(
                """SELECT id, title, due_date, status FROM todos
                   WHERE user_id = ? AND session_id = ? AND id = ?""",
                scope,
            ).fetchone()
            if row is None:
                raise ToolError("TODO_NOT_FOUND", "当前会话中找不到该待办，请核对待办 ID。")
            return dict(row)


class TodoAddTool(Tool[TodoAddArgs]):
    name = "todo_add"
    description = "用户明确要求记录待办且所设条件已经满足时，向当前会话添加一条待办。不会推送通知。"
    args_model = TodoAddArgs
    side_effect = True

    def __init__(self, store: TodoStore) -> None:
        self.store = store

    async def execute(self, args: TodoAddArgs, context: ToolContext) -> dict:
        return await asyncio.to_thread(self.store.add, args, context)


class TodoListTool(Tool[TodoListArgs]):
    name = "todo_list"
    description = "查询当前会话中待办的最新状态和 ID，默认只列出未完成的待办。"
    args_model = TodoListArgs

    def __init__(self, store: TodoStore) -> None:
        self.store = store

    async def execute(self, args: TodoListArgs, context: ToolContext) -> dict:
        return await asyncio.to_thread(self.store.list_todos, args, context)


class TodoCompleteTool(Tool[TodoCompleteArgs]):
    name = "todo_complete"
    description = "根据用户要求将当前会话的一条待办标记完成。ID 不明时先用 todo_list 查询。"
    args_model = TodoCompleteArgs
    side_effect = True

    def __init__(self, store: TodoStore) -> None:
        self.store = store

    async def execute(self, args: TodoCompleteArgs, context: ToolContext) -> dict:
        return await asyncio.to_thread(self.store.complete, args, context)
