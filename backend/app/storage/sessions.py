"""SQLite persistence. No transaction spans a model or tool call."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.agent.models import FinalAnswer, RunResult, RunStatus, TokenUsage, ToolCall
from app.trace.recorder import TraceEvent, duration_ms, insert_event, redact


class SessionError(Exception):
    """User-facing session access or storage failure."""


class SessionNotFound(SessionError):
    """Unknown and inaccessible records are indistinguishable to callers."""


class RequestConflict(SessionError):
    """An idempotency key was reused for a different message."""


@dataclass(frozen=True, slots=True)
class Session:
    id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str
    summary: str = ""
    summary_until_seq: int = 0
    memory_json: str | None = None


@dataclass(frozen=True, slots=True)
class Message:
    seq: int
    run_id: str
    status: str
    role: str
    content: str
    tool_name: str | None
    tool_call_id: str | None
    tool_arguments: dict[str, Any] | None
    created_at: str


@dataclass(frozen=True, slots=True)
class Run:
    id: str
    user_id: str
    session_id: str


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


class SessionStore:
    def __init__(self, db_path: Path) -> None:
        self.path = Path(db_path).resolve()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            schema = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
            with self._connect() as db:
                # Serialize the schema check and migration across concurrent CLI launches.
                db.executescript("BEGIN IMMEDIATE;\n" + schema)
                columns = {row["name"] for row in db.execute("PRAGMA table_info(sessions)")}
                if "summary" not in columns:
                    db.execute("ALTER TABLE sessions ADD COLUMN summary TEXT NOT NULL DEFAULT ''")
                if "summary_until_seq" not in columns:
                    db.execute("ALTER TABLE sessions ADD COLUMN summary_until_seq INTEGER NOT NULL DEFAULT 0")
                if "memory_json" not in columns:
                    db.execute("ALTER TABLE sessions ADD COLUMN memory_json TEXT")
        except OSError as exc:
            raise SessionError("无法初始化会话数据库，请检查路径和权限。") from exc

    @contextmanager
    def _connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA foreign_keys = ON")
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        except sqlite3.Error as exc:
            raise SessionError("会话数据库读写失败，请检查文件权限或稍后重试。") from exc

    @staticmethod
    def _owned(db: sqlite3.Connection, user_id: str, session_id: str) -> Session:
        row = db.execute(
            "SELECT * FROM sessions WHERE user_id = ? AND id = ?", (user_id, session_id)
        ).fetchone()
        if row is None:
            raise SessionNotFound("会话不存在或无权访问。")
        return Session(**row)

    def create_session(self, user_id: str, title: str = "新会话") -> Session:
        return self.ensure_session(user_id, uuid4().hex, title)

    def get_session(self, user_id: str, session_id: str) -> Session:
        with self._connect() as db:
            return self._owned(db, user_id, session_id)

    @staticmethod
    def _run_data(row: sqlite3.Row | None) -> dict[str, Any]:
        if row is None:
            raise SessionNotFound("执行记录不存在或无权访问。")
        run = dict(row)
        run["duration_ms"] = duration_ms(row["started_at"], row["finished_at"] or _now())
        if run["error_message"]:
            run["error_message"] = redact(run["error_message"])
        return run

    def get_run(self, user_id: str, run_id: str) -> dict[str, Any]:
        with self._connect() as db:
            return self._run_data(db.execute(
                """SELECT r.* FROM runs r JOIN sessions s ON s.id = r.session_id
                   WHERE s.user_id = ? AND r.id = ?""", (user_id, run_id),
            ).fetchone())

    def get_run_by_request(self, user_id: str, session_id: str, request_id: str) -> dict[str, Any]:
        with self._connect() as db:
            self._owned(db, user_id, session_id)
            return self._run_data(db.execute(
                "SELECT * FROM runs WHERE session_id = ? AND request_id = ?",
                (session_id, request_id),
            ).fetchone())

    def traces(self, user_id: str, run_id: str) -> list[dict[str, Any]]:
        self.get_run(user_id, run_id)
        with self._connect() as db:
            rows = db.execute("SELECT * FROM traces WHERE run_id = ? ORDER BY id", (run_id,))
            return [dict(row) | {"details": json.loads(row["details"])} for row in rows]

    def record_trace(self, run: Run, event: TraceEvent) -> None:
        with self._connect(write=True) as db:
            self._check_run(db, run)
            insert_event(db, run.id, event, _now())
            # Keep the run visible to a second request while the model or tool is pending.
            if event.event_type in ("LLM_REQUEST", "LLM_RESPONSE", "CONTEXT_COMPRESSED"):
                db.execute(
                    """UPDATE runs SET step_count = MAX(step_count, ?),
                              input_tokens = input_tokens + ?, output_tokens = output_tokens + ?
                       WHERE id = ?""",
                    (event.step_index, event.details.get("input_tokens", 0),
                     event.details.get("output_tokens", 0), run.id),
                )

    def ensure_session(self, user_id: str, session_id: str, title: str = "新会话") -> Session:
        if not user_id.strip() or not session_id.strip():
            raise SessionError("用户和会话 ID 不能为空。")
        now = _now()
        with self._connect(write=True) as db:
            db.execute(
                """INSERT INTO sessions (id, user_id, title, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING""",
                (session_id, user_id, title.strip() or "新会话", now, now),
            )
            return self._owned(db, user_id, session_id)

    def list_sessions(self, user_id: str) -> list[Session]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM sessions WHERE user_id = ? ORDER BY updated_at DESC, id", (user_id,)
            )
            return [Session(**row) for row in rows]

    def save_summary(
        self, user_id: str, session_id: str, summary: str, until_seq: int, *, expected_seq: int,
        memory: dict[str, str] | None = None,
    ) -> None:
        """Advance the summary only if it was built from the current checkpoint."""
        if not isinstance(summary, str) or not summary.strip():
            raise SessionError("不能保存空摘要。")
        with self._connect(write=True) as db:
            session = self._owned(db, user_id, session_id)
            if session.summary_until_seq != expected_seq or until_seq <= expected_seq:
                raise SessionError("历史摘要进度已变化或未向前推进。")
            boundary = db.execute(
                """SELECT 1 FROM messages m JOIN runs r ON m.run_id = r.id
                   WHERE m.session_id = ? AND m.seq = ? AND r.status = 'completed'
                     AND m.role = 'assistant' AND m.tool_name IS NULL AND trim(m.content) <> ''
                     AND m.seq = (SELECT MAX(seq) FROM messages WHERE run_id = m.run_id)""",
                (session_id, until_seq),
            ).fetchone()
            if not boundary:
                raise SessionError("摘要必须覆盖到已完成轮次的最终回答。")
            db.execute(
                "UPDATE sessions SET summary = ?, summary_until_seq = ?, memory_json = ? WHERE id = ?",
                (summary, until_seq, json.dumps(memory, ensure_ascii=False) if memory is not None else None,
                 session_id),
            )

    def backfill_memory(
        self, user_id: str, session_id: str, until_seq: int, memory: dict[str, str],
    ) -> None:
        """Index already summarized transcripts once, without replacing a newer checkpoint."""
        with self._connect(write=True) as db:
            self._owned(db, user_id, session_id)
            db.execute(
                """UPDATE sessions SET memory_json = ? WHERE id = ?
                   AND summary_until_seq = ? AND memory_json IS NULL""",
                (json.dumps(memory, ensure_ascii=False), session_id, until_seq),
            )

    def history(
        self, user_id: str, session_id: str, *, completed_only: bool = False, after_seq: int = 0
    ) -> list[Message]:
        with self._connect() as db:
            self._owned(db, user_id, session_id)
            rows = db.execute(
                """SELECT m.seq, m.run_id, r.status, m.role, m.content, m.tool_name,
                          m.tool_call_id, m.tool_arguments, m.created_at
                   FROM messages m JOIN runs r ON m.run_id = r.id
                   WHERE m.session_id = ? AND m.seq > ? AND (? = 0 OR r.status = 'completed')
                   ORDER BY m.seq""",
                (session_id, after_seq, completed_only),
            )
            messages = []
            for row in rows:
                values = dict(row)
                if values["tool_arguments"] is not None:
                    values["tool_arguments"] = json.loads(values["tool_arguments"])
                messages.append(Message(**values))
            return messages

    def begin_run(
        self, user_id: str, session_id: str, request_id: str, text: str
    ) -> Run | RunResult:
        """Called under the session lock. A running predecessor lost its worker."""
        now = _now()
        with self._connect(write=True) as db:
            session = self._owned(db, user_id, session_id)
            interrupted = db.execute(
                """UPDATE runs SET status = 'interrupted', finished_at = ?,
                          error_message = '上次执行被中断。'
                   WHERE session_id = ? AND status = 'running' RETURNING *""",
                (now, session_id),
            ).fetchall()
            for row in interrupted:
                self._record_finish(db, row)
            previous = db.execute(
                "SELECT * FROM runs WHERE session_id = ? AND request_id = ?",
                (session_id, request_id),
            ).fetchone()
            if previous:
                return self._replay(db, previous, text)

            run = Run(uuid4().hex, user_id, session_id)
            db.execute(
                """INSERT INTO runs (id, session_id, request_id, status, started_at)
                   VALUES (?, ?, ?, 'running', ?)""",
                (run.id, session_id, request_id, now),
            )
            insert_event(db, run.id, TraceEvent("RUN_STARTED", 0, "running"), now)
            seq = self._next_seq(db, run)
            db.execute(
                """INSERT INTO messages (session_id, seq, run_id, role, content, created_at)
                   VALUES (?, ?, ?, 'user', ?, ?)""",
                (session_id, seq, run.id, text, now),
            )
            title = session.title
            if seq == 1 and title == "新会话":
                title = " ".join(text.split())[:32]
            db.execute("UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?", (title, now, session_id))
            return run

    @staticmethod
    def _replay(db: sqlite3.Connection, run: sqlite3.Row, text: str) -> RunResult:
        rows = db.execute(
            """SELECT role, content, is_refusal FROM messages
               WHERE run_id = ? AND tool_name IS NULL ORDER BY seq""",
            (run["id"],),
        ).fetchall()
        if not rows or rows[0]["content"] != text:
            raise RequestConflict("该请求 ID 已用于另一条消息。")
        status = RunStatus(run["status"])
        answer = None
        if status == RunStatus.COMPLETED:
            answer = FinalAnswer(rows[-1]["content"], is_refusal=bool(rows[-1]["is_refusal"]))
        return RunResult(
            status, run["step_count"], TokenUsage(run["input_tokens"], run["output_tokens"]),
            decision=answer, error=run["error_message"],
        )

    @staticmethod
    def _next_seq(db: sqlite3.Connection, run: Run) -> int:
        return db.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM messages WHERE session_id = ?",
            (run.session_id,),
        ).fetchone()[0]

    def _check_run(self, db: sqlite3.Connection, run: Run) -> None:
        self._owned(db, run.user_id, run.session_id)
        active = db.execute(
            "SELECT 1 FROM runs WHERE id = ? AND session_id = ? AND status = 'running'",
            (run.id, run.session_id),
        ).fetchone()
        if not active:
            raise SessionNotFound("该次请求已结束或不存在。")

    def record_tool(self, run: Run, call: ToolCall, result: dict[str, Any]) -> None:
        """Insert both sides of the observation in one transaction."""
        now = _now()
        arguments = json.dumps(call.arguments, ensure_ascii=False, allow_nan=False)
        output = json.dumps(result, ensure_ascii=False, allow_nan=False)
        with self._connect(write=True) as db:
            self._check_run(db, run)
            seq = self._next_seq(db, run)
            db.executemany(
                """INSERT INTO messages (session_id, seq, run_id, role, content, tool_name,
                                         tool_call_id, tool_arguments, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (run.session_id, seq, run.id, "assistant", "", call.name, call.call_id, arguments, now),
                    (run.session_id, seq + 1, run.id, "tool", output, call.name, call.call_id, None, now),
                ],
            )

    def finish_run(self, run: Run, result: RunResult) -> None:
        now = _now()
        with self._connect(write=True) as db:
            self._check_run(db, run)
            if result.status == RunStatus.COMPLETED:
                if not isinstance(result.decision, FinalAnswer):
                    raise SessionError("无法保存缺少最终回答的对话。")
                db.execute(
                    """INSERT INTO messages (session_id, seq, run_id, role, content, is_refusal, created_at)
                       VALUES (?, ?, ?, 'assistant', ?, ?, ?)""",
                    (run.session_id, self._next_seq(db, run), run.id, result.decision.text,
                     result.decision.is_refusal, now),
                )
            finished = db.execute(
                """UPDATE runs SET status = ?, step_count = MAX(step_count, ?),
                          input_tokens = MAX(input_tokens, ?), output_tokens = MAX(output_tokens, ?),
                          error_message = ?, finished_at = ? WHERE id = ? RETURNING *""",
                (result.status, result.step_count, result.usage.input_tokens, result.usage.output_tokens,
                 redact(result.error) if result.error else None, now, run.id),
            ).fetchone()
            self._record_finish(db, finished)
            db.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, run.session_id))

    @staticmethod
    def _record_finish(db: sqlite3.Connection, row: sqlite3.Row) -> None:
        completed = row["status"] == RunStatus.COMPLETED
        event = TraceEvent(
            "RUN_COMPLETED" if completed else "RUN_FAILED", row["step_count"],
            "completed" if completed else "failed",
            duration_ms=duration_ms(row["started_at"], row["finished_at"]),
            details={"status": row["status"], "error": row["error_message"],
                     "input_tokens": row["input_tokens"], "output_tokens": row["output_tokens"]},
        )
        insert_event(db, row["id"], event, row["finished_at"])
