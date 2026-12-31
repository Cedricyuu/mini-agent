"""Coordinate one conversation at a time without holding a database write lock."""

import asyncio
import json
from collections.abc import Callable
from typing import Any
from uuid import NAMESPACE_URL, uuid4, uuid5
from weakref import WeakValueDictionary

from filelock import AsyncFileLock, Timeout

from app.agent.memory import remember
from app.agent.models import RunResult, RunStatus, TokenUsage, ToolCall
from app.agent.runtime import AgentRuntime
from app.storage.sessions import Message, SessionError, SessionStore
from app.tools.base import ToolContext
from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry
from app.trace.recorder import TraceEvent


def _model_items(messages: list[Message]) -> list[dict[str, Any]]:
    """Restore completed turns without persisting the provider's opaque reasoning items."""
    items: list[dict[str, Any]] = []
    pending: dict[tuple[str, str], str] = {}
    for message in messages:
        if message.tool_call_id is None:
            items.append({"role": message.role, "content": message.content})
            continue
        # Model call IDs are unique within one run, but may recur on later turns.
        key = (message.run_id, message.tool_call_id)
        if message.role == "assistant":
            pending[key] = f"call_history_{message.seq}"
            items.append({
                "type": "function_call",
                "call_id": pending[key],
                "name": message.tool_name,
                "arguments": json.dumps(message.tool_arguments, ensure_ascii=False),
            })
        elif message.role == "tool":
            call_id = pending.pop(key, None)
            if call_id is None:
                raise SessionError("历史工具结果缺少对应的调用。")
            result = json.loads(message.content)
            result["call_id"] = call_id
            items.append({
                "type": "function_call_output",
                "call_id": call_id,
                "output": json.dumps(result, ensure_ascii=False),
            })
    if pending:
        raise SessionError("历史工具调用缺少对应的结果。")
    return items


async def _write[T](operation: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """A cancelled request must not release its session lock ahead of a SQLite worker."""
    worker = asyncio.create_task(asyncio.to_thread(operation, *args, **kwargs))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        await worker
        raise


class SessionManager:
    def __init__(self, store: SessionStore, runtime: AgentRuntime, registry: ToolRegistry) -> None:
        self.store = store
        self.runtime = runtime
        self.registry = registry
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    async def chat(
        self, user_id: str, session_id: str, question: str, *, request_id: str | None = None
    ) -> RunResult:
        if not question.strip():
            raise SessionError("消息不能为空。")
        if request_id is None:
            request_id = uuid4().hex
        if not request_id.strip():
            raise SessionError("请求 ID 不能为空。")

        # Queue in arrival order locally. Other CLI processes use the same OS lock.
        lock = self._locks.setdefault(session_id, asyncio.Lock())
        key = uuid5(NAMESPACE_URL, session_id).hex
        file_lock = AsyncFileLock(f"{self.store.path}.{key}.lock", timeout=self.runtime.run_timeout + 5)
        try:
            async with lock, file_lock:
                return await self._chat_locked(user_id, session_id, request_id, question)
        except Timeout as exc:
            raise SessionError("该会话仍在处理上一条消息，请稍后再试。") from exc

    async def _chat_locked(
        self, user_id: str, session_id: str, request_id: str, question: str
    ) -> RunResult:
        run = await _write(self.store.begin_run, user_id, session_id, request_id, question)
        if isinstance(run, RunResult):
            return run
        context = ToolContext(user_id, session_id, request_id)
        executor = ToolExecutor(self.registry, context)

        async def trace(event: TraceEvent) -> None:
            await _write(self.store.record_trace, run, event)

        async def execute(call: ToolCall) -> dict[str, Any]:
            output = await executor.execute(call)
            await _write(self.store.record_tool, run, call, output)
            return output

        try:
            session = await asyncio.to_thread(self.store.get_session, user_id, session_id)
            cursor = session.summary_until_seq
            backfill = cursor > 0 and session.memory_json is None
            messages = await asyncio.to_thread(
                self.store.history, user_id, session_id, completed_only=True,
                after_seq=0 if backfill else cursor,
            )
            memory = json.loads(session.memory_json or "{}")
            if backfill:
                old = [m for m in messages if m.seq <= cursor]
                memory = remember({}, _model_items(old))
                await _write(self.store.backfill_memory, user_id, session_id, cursor, memory)
                messages = messages[len(old):]

            history = _model_items(messages)
            endings = [(index, m.seq) for index, m in enumerate(messages, 1)
                       if m.role == "assistant" and m.tool_name is None]
            covered = start = 0

            async def save_summary(text: str, count: int) -> dict[str, str]:
                nonlocal covered, start, cursor, memory
                end, until = endings[covered + count - 1]
                updated = remember(memory, history[start:end])
                await _write(
                    self.store.save_summary, user_id, session_id, text, until,
                    expected_seq=cursor, memory=updated,
                )
                covered += count
                start, cursor, memory = end, until, updated
                return memory

            result = await self.runtime.run(
                question, tools=self.registry.specs(), execute_tool=execute,
                history=history, now=context.now, memory=memory,
                summary=session.summary, save_summary=save_summary, trace=trace,
            )
        except (asyncio.CancelledError, Exception):
            interrupted = RunResult(RunStatus.INTERRUPTED, 0, TokenUsage(), error="执行被中断。")
            await _write(self.store.finish_run, run, interrupted)
            raise
        await _write(self.store.finish_run, run, result)
        return result
