"""One independent user request per run, with at most one tool per decision."""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from itertools import chain
from time import perf_counter
from typing import Any

from app.agent.compressor import compress
from app.agent.context import ContextLimitError, ContextManager, Item
from app.agent.guard import LoopGuard
from app.agent.memory import remember
from app.agent.models import (
    FinalAnswer,
    ModelResponse,
    RunResult,
    RunStatus,
    TokenUsage,
    ToolCall,
    ToolSpec,
)
from app.agent.parser import InvalidModelOutput, parse_output
from app.agent.prompt import DEFAULT_INSTRUCTIONS
from app.llm.base import LLMAdapter, ModelError
from app.trace.recorder import TraceEvent, TraceHandler, discard

ToolHandler = Callable[[ToolCall], Awaitable[dict[str, Any]]]
SummaryHandler = Callable[[str, int], Awaitable[dict[str, str] | None]]
logger = logging.getLogger(__name__)


def _elapsed(started: float) -> float:
    return round((perf_counter() - started) * 1000, 2)


class AgentRuntime:
    def __init__(
        self,
        llm: LLMAdapter,
        *,
        instructions: str = DEFAULT_INSTRUCTIONS,
        max_steps: int = 8,
        max_retries: int = 2,
        run_timeout: float = 90,
        model_timeout: float = 30,
        tool_timeout: float = 10,
        context: ContextManager | None = None,
        max_repeats: int = 3,
    ) -> None:
        if max_steps < 1 or max_retries < 0:
            raise ValueError("max_steps must be positive and max_retries non-negative")
        if min(run_timeout, model_timeout, tool_timeout) <= 0:
            raise ValueError("Timeouts must be positive")
        self.llm = llm
        self.instructions = instructions
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.run_timeout = run_timeout
        self.model_timeout = model_timeout
        self.tool_timeout = tool_timeout
        self.context = context or ContextManager()
        if getattr(llm, "max_output_tokens", 0) > self.context.output_tokens:
            raise ValueError("Model output limit exceeds the reserved token budget")
        self.max_repeats = max_repeats

    async def run(
        self,
        user_input: str,
        *,
        tools: Sequence[ToolSpec] = (),
        execute_tool: ToolHandler | None = None,
        history: Sequence[dict[str, Any]] = (),
        now: datetime | None = None,
        summary: str = "",
        memory: dict[str, str] | None = None,
        save_summary: SummaryHandler | None = None,
        trace: TraceHandler = discard,
    ) -> RunResult:
        """Without an executor, return the requested call without performing any action."""
        if not user_input.strip():
            raise ValueError("User input must not be empty")
        tools = tuple(tools)
        names = {tool.name for tool in tools}
        if len(names) != len(tools) or any(not name.strip() for name in names):
            raise ValueError("Tool names must be unique and non-empty")

        # Keep both the caller's history and the runtime configuration immutable.
        current: list[Item] = [{"role": "user", "content": user_input}]
        instructions = self.instructions
        if now is not None:
            instructions += f"\n用户本地时间为 {now.isoformat(timespec='minutes')}。"
        used_call_ids: set[str] = set()
        guard = LoopGuard(self.max_repeats)
        usage = TokenUsage()
        step = 0
        try:
            async with asyncio.timeout(self.run_timeout):
                turns = self.context.turns(history)
                calls_left = self.context.max_summary_calls
                summary_time = self.run_timeout / 2
                summary_failed = False
                facts = memory or {}
                while step < self.max_steps:
                    # A longer note or a tool response can evict more turns. Recheck
                    # before every decision, sharing one compression budget per run.
                    while True:
                        context_start = perf_counter()
                        window = self.context.build(instructions, tools, turns, current, summary, facts)
                        if not window.omitted_turns:
                            break
                        if summary_failed:
                            # Extract from the uncommitted prefix only for this decision.
                            # Never evict another turn just to include these fallback fields.
                            missing = chain.from_iterable(turns[:window.omitted_turns])
                            fallback = remember(facts, missing)
                            if fallback != facts:
                                extra = self.context.build(instructions, tools, turns, current, summary, fallback)
                                if extra.omitted_turns <= window.omitted_turns:
                                    window = extra
                            break
                        summary_start = perf_counter()
                        omitted = window.omitted_turns

                        def fits_local_note(note: str) -> bool:
                            # Check the actual next decision, including field and framing costs.
                            projected = remember(facts, chain.from_iterable(turns[:omitted]))
                            plan = self.context.build(
                                instructions, tools, turns[omitted:], current, note, projected,
                            )
                            return (plan.has_summary and not plan.omitted_turns
                                    and plan.memory_fields == len(projected))

                        update = await compress(
                            self.llm, self.context, summary, turns[:omitted],
                            timeout=summary_time, max_calls=calls_left, call_timeout=self.model_timeout,
                            fits=fits_local_note,
                        )
                        usage += update.usage
                        calls_left -= update.requests
                        summary_time -= perf_counter() - summary_start
                        summary_failed = update.error is not None
                        count = update.covered_turns
                        if count:
                            saved = await save_summary(update.text, count) if save_summary else None
                            facts = saved if saved is not None else remember(
                                facts, chain.from_iterable(turns[:count]),
                            )
                            summary = update.text
                            turns = turns[count:]
                        await trace(TraceEvent(
                            "CONTEXT_COMPRESSED", step, "failed" if summary_failed else "completed",
                            duration_ms=_elapsed(summary_start),
                            details={
                                "covered_turns": count,
                                "requested_turns": window.omitted_turns,
                                "method": "local" if count and not update.requests else "model",
                                "folded_lines": update.folded_lines,
                                "requests": update.requests,
                                "fragments": update.fragments,
                                "error": update.error,
                                "input_tokens": update.usage.input_tokens,
                                "output_tokens": update.usage.output_tokens,
                            },
                        ))
                    step += 1
                    logger.info(
                        "step=%s estimated_input=%s limit=%s recent_turns=%s",
                        step, window.input_tokens, self.context.input_limit,
                        len(turns) - window.omitted_turns,
                    )
                    await trace(TraceEvent(
                        "CONTEXT_BUILT", step, duration_ms=_elapsed(context_start),
                        details={
                            "estimated_input": window.input_tokens,
                            "input_limit": self.context.input_limit,
                            "recent_turns": len(turns) - window.omitted_turns,
                            "tool_count": len(tools),
                            "has_summary": window.has_summary,
                            "summary_skipped": bool(summary) and not window.has_summary,
                            "uncovered_turns": window.omitted_turns,
                            "memory_fields": window.memory_fields,
                        },
                    ))
                    await trace(TraceEvent("LLM_REQUEST", step, "running"))
                    started = perf_counter()
                    response = None
                    try:
                        response = await self._generate(window.items, tools, instructions, trace, step)
                        usage += response.usage
                        decision = parse_output(response)
                    except (ModelError, InvalidModelOutput, TimeoutError, asyncio.CancelledError) as exc:
                        await trace(TraceEvent(
                            "LLM_RESPONSE", step, "failed", duration_ms=_elapsed(started),
                            details={
                                "error": type(exc).__name__,
                                "input_tokens": response.usage.input_tokens if response else 0,
                                "output_tokens": response.usage.output_tokens if response else 0,
                            },
                        ))
                        raise
                    await trace(TraceEvent(
                        "LLM_RESPONSE", step, duration_ms=_elapsed(started),
                        tool_name=decision.name if isinstance(decision, ToolCall) else None,
                        details={
                            "decision": "tool_call" if isinstance(decision, ToolCall) else "final_answer",
                            "summary": decision.reasoning_summary,
                            "input_tokens": response.usage.input_tokens,
                            "output_tokens": response.usage.output_tokens,
                        },
                    ))
                    if isinstance(decision, FinalAnswer):
                        return RunResult(RunStatus.COMPLETED, step, usage, decision)

                    if decision.name not in names:
                        raise InvalidModelOutput("Tool was not offered in this run")
                    if decision.call_id in used_call_ids:
                        raise InvalidModelOutput("Duplicate tool call ID")
                    if execute_tool is None:
                        return RunResult(RunStatus.TOOL_REQUESTED, step, usage, decision)
                    # Never start an action if there is no step left to observe its result.
                    if step == self.max_steps:
                        break

                    # Check the minimum continuation before a tool can change external state.
                    current.extend(response.output)
                    observation = {
                        "type": "function_call_output",
                        "call_id": decision.call_id,
                        "output": '{"truncated":true}',
                    }
                    self.context.build(instructions, tools, (), [*current, observation])
                    used_call_ids.add(decision.call_id)
                    tool_details = {"arguments": decision.arguments, "call_id": decision.call_id}
                    await trace(TraceEvent(
                        "TOOL_STARTED", step, "running", decision.name, details=tool_details,
                    ))
                    started = perf_counter()
                    try:
                        async with asyncio.timeout(self.tool_timeout):
                            result = await execute_tool(decision)
                        output = json.dumps(result, ensure_ascii=False, allow_nan=False)
                    except (Exception, asyncio.CancelledError) as exc:
                        await trace(TraceEvent(
                            "TOOL_FAILED", step, "failed", decision.name, _elapsed(started),
                            tool_details | {"result": {"success": False, "error_code": type(exc).__name__}},
                        ))
                        if isinstance(exc, (TimeoutError, asyncio.CancelledError)):
                            raise
                        # A handler may already have changed external state. Do not replay it.
                        return RunResult(RunStatus.FAILED, step, usage, error="Tool handler failed")

                    success = result.get("success", True)
                    await trace(TraceEvent(
                        "TOOL_COMPLETED" if success else "TOOL_FAILED",
                        step, "completed" if success else "failed", decision.name,
                        _elapsed(started), tool_details | {"result": result},
                    ))
                    if guard.observe(decision, result):
                        return RunResult(
                            RunStatus.LOOP_DETECTED, step, usage,
                            error=f"工具 {decision.name} 连续 {self.max_repeats} 次返回相同结果，已停止重复调用。",
                        )
                    current.append(observation | {"output": output})
        except ContextLimitError as exc:
            return RunResult(RunStatus.CONTEXT_LIMIT, step, usage, error=str(exc))
        except TimeoutError:
            return RunResult(RunStatus.TIMEOUT, step, usage, error="Execution timed out")
        except (InvalidModelOutput, ModelError) as exc:
            return RunResult(RunStatus.FAILED, step, usage, error=str(exc))

        return RunResult(RunStatus.MAX_STEPS_REACHED, step, usage, error="Step limit reached")

    async def _generate(
        self, items: list[dict[str, Any]], tools: Sequence[ToolSpec], instructions: str,
        trace: TraceHandler, step: int,
    ) -> ModelResponse:
        # Retry just this request, never the tool or the entire run.
        retries = 0
        while True:
            try:
                async with asyncio.timeout(self.model_timeout):
                    return await self.llm.generate(
                        instructions=instructions, items=items, tools=tools
                    )
            except (TimeoutError, ModelError) as exc:
                if isinstance(exc, ModelError) and not exc.retryable:
                    raise
                if retries >= self.max_retries:
                    raise
                delay = 0.25 * 2**retries
                retries += 1
                await trace(TraceEvent(
                    "RETRY", step, "retrying",
                    details={"attempt": retries, "delay_ms": delay * 1000, "reason": type(exc).__name__},
                ))
                await asyncio.sleep(delay)
