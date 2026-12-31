"""Scripted examples for the separate, keyless web demo. No model or weather API calls."""

import json
import re
from collections.abc import Sequence
from datetime import timedelta
from uuid import uuid4
from zoneinfo import ZoneInfo

from app.agent.compressor import SUMMARY_PROMPT
from app.agent.context import Item, estimate_tokens, tokens
from app.agent.models import ModelResponse, RunStatus, TokenUsage, ToolSpec
from app.session.manager import SessionManager
from app.storage.sessions import SessionStore
from app.tools.base import Tool, ToolContext, ToolError
from app.tools.weather import WeatherArgs


REPORT = "帮我找一下周报模板"
WEEKLY = "帮我写周报并记个提交周报的待办。本周完成登录联调，下周做回归测试。"
INTRODUCTIONS = {"我叫小林。": "小林", "我叫小周。": "小周"}
RECALL = "我叫什么名字？"
ALLOWANCE = "出差 5 天有多少补贴？"
UMBRELLA = "帮我查一下上海明天的天气，如果下雨就记个带伞的待办。"
RAIN = "上海明天会下雨吗？"
CALCULATE = "帮我计算 128 × 32"
FOLLOW_UP = "再乘以 0.85"
LIST = "我的待办有哪些？"
COMPLETE = "把刚才的待办标为完成"


class DemoWeatherTool(Tool[WeatherArgs]):
    name = "weather"
    description = "本地演示，仅提供上海明天的模拟天气。"
    args_model = WeatherArgs

    async def execute(self, args: WeatherArgs, context: ToolContext) -> dict:
        tomorrow = context.now.astimezone(ZoneInfo("Asia/Shanghai")).date() + timedelta(days=1)
        if args.city != "上海" or args.date not in ("明天", tomorrow.isoformat()):
            raise ToolError("DEMO_ONLY", self.description)
        return {
            "mock": True, "source": "模拟天气", "city": "上海", "date": tomorrow.isoformat(),
            "condition": "小雨", "temp_min_c": 18, "temp_max_c": 23, "rain_mm": 3.2,
            "has_rain": True, "timezone": "Asia/Shanghai",
        }


def _call(name: str, **args) -> Item:
    return {
        "type": "function_call", "name": name, "call_id": "call_" + uuid4().hex,
        "arguments": json.dumps(args, ensure_ascii=False),
    }


def _facts(items: Sequence[Item]) -> dict:
    """Remember explicit introductions and successful tool results from this session."""
    facts = {}
    for index, item in enumerate(items):
        if (item.get("role") == "user" and isinstance(item.get("content"), str)
                and item["content"] in INTRODUCTIONS):
            facts["称呼"] = INTRODUCTIONS[item["content"]]
        if item.get("type") != "function_call_output" or not index:
            continue
        result = json.loads(item["output"])
        if not result.get("success") or result.get("truncated"):
            continue
        name, data = items[index - 1]["name"], result["data"]
        if name == "calculator":
            facts["上次计算结果"] = data["result"]
        elif name == "todo_add":
            facts["上次添加的待办编号"] = data["id"]
        elif name == "weather":
            facts["模拟天气"] = f"{data['city']} {data['date']} {data['condition']}"
    return facts


def _saved_facts(note: str) -> dict:
    """Read the demo's JSON summary and subsequent compact question/answer records."""
    facts = {}
    for line in note.split("\n"):
        if line.startswith("历史字段（"):
            break
        entry = json.loads(line)
        if "用户" in entry:
            facts.update(_facts([{"role": "user", "content": entry["用户"]}]))
        else:
            facts.update(entry)
    return facts


def _summary(items: Sequence[Item]) -> str:
    facts = {}
    for item in items:
        label, _, body = item["content"].partition("\n")
        if label == "旧摘要":
            facts.update(_saved_facts(body))
        elif label == "历史轮次":
            facts.update(_facts(json.loads(body)))
    return json.dumps(facts, ensure_ascii=False)


def _first_step(question: str, history: Sequence[Item]) -> Item | str:
    if question in INTRODUCTIONS:
        return f"你好，{INTRODUCTIONS[question]}！"
    if question in (UMBRELLA, RAIN):
        return _call("weather", city="上海", date="明天")
    if question in (REPORT, WEEKLY, ALLOWANCE):
        return _call("search", query="出差补贴标准" if question == ALLOWANCE else "周报模板", top_k=1)
    if question == CALCULATE:
        return _call("calculator", expression="128 × 32")
    if question == LIST:
        return _call("todo_list", status="pending")
    if question in (FOLLOW_UP, COMPLETE, RECALL):
        facts = {}
        if history and history[0].get("role") == "assistant":
            facts.update(_saved_facts(history[0]["content"].split("\n", 1)[1]))
        facts.update(_facts(history))
        if question == RECALL:
            return f"你叫{facts['称呼']}。" if "称呼" in facts else "你还没在这个会话里告诉我名字。"
        if question == COMPLETE:
            if "上次添加的待办编号" in facts:
                return _call("todo_complete", todo_id=facts["上次添加的待办编号"])
            return "这个会话还没有添加过待办。"
        if "上次计算结果" in facts:
            return _call("calculator", expression=f"{facts['上次计算结果']} × 0.85")
        return f"这个会话还没有计算结果。请先试试“{CALCULATE}”。"
    if question == "你好":
        return f"你好！我是 Mini Agent。这里是本地演示，你可以试试“{RAIN}”或“{CALCULATE}”。"
    return f"本地演示只支持预设示例。请试试“{REPORT}”或“{ALLOWANCE}”。配置模型后即可自由聊天。"


def _next_step(question: str, call: Item, result: dict) -> Item | str:
    if result.get("truncated"):
        return "结果太长，请在执行记录中查看详情。"
    if not result.get("success"):
        return result.get("error_message") or "没有取得完整的工具结果。"
    name, data = call["name"], result["data"]
    if name == "weather":
        if not data["has_rain"]:
            return "模拟天气显示上海明天无雨。"
        if question == UMBRELLA:
            return _call("todo_add", title="出门记得带伞", due_date=data["date"])
        return "模拟天气显示上海明天有小雨，出门记得带伞。"
    if name == "todo_add":
        if question == WEEKLY:
            return (
                "**工作周报**\n\n"
                "- 本周完成了登录联调。\n"
                "- 暂未提供关键指标。\n"
                "- 暂未提供风险与协助需求。\n"
                "- 下周计划开展回归测试。\n\n"
                f"已按模拟知识库的模板整理，并添加待办「{data['title']}」。"
            )
        return "上海明天有小雨，出门记得带伞。已帮你添加待办。"
    if name == "todo_complete":
        return f"已完成待办「{data['title']}」。"
    if name == "todo_list":
        rows = [f"- {t['title']}（{t['due_date'] or '无截止日期'}）" for t in data["todos"]]
        return "当前待办\n\n" + "\n".join(rows) if rows else "当前会话没有未完成的待办。"
    if name == "search":
        if not data["results"]:
            return "模拟知识库没有找到相关资料。"
        document = data["results"][0]
        if question == REPORT:
            return f"**{document['title']}**\n\n{document['content']}\n\n来源：{document['source']}"
        if question == WEEKLY:
            return _call("todo_add", title="提交周报", due_date=None)
        rate = re.search(r"每天\s*(\d+)\s*元", document["content"])
        if not rate:
            return "模拟知识库中没有明确的每日补贴标准。"
        return _call("calculator", expression=f"{rate[1]} × 5")
    if name == "calculator":
        expression = json.loads(call["arguments"])["expression"]
        if question == ALLOWANCE:
            return f"按模拟知识库的出差补贴标准，5 天合计 **{data['result']} 元**。\n\n{expression} = {data['result']} 元"
        return f"{expression} = **{data['result']}**"
    return "本地演示没有匹配的工具结果。"


class DemoAdapter:
    """Fixed example scripts only. All state comes from the current session's input."""

    async def generate(
        self, *, instructions: str, items: Sequence[Item], tools: Sequence[ToolSpec],
    ) -> ModelResponse:
        if instructions.startswith(SUMMARY_PROMPT):
            step = _summary(items)
        else:
            index = max(i for i, item in enumerate(items) if item.get("role") == "user")
            question = items[index]["content"].strip()
            if items[-1].get("type") == "function_call_output":
                step = _next_step(question, items[-2], json.loads(items[-1]["output"]))
            else:
                step = _first_step(question, items[:index])
        output = ({"type": "message", "content": [{"type": "output_text", "text": step}]}
                  if isinstance(step, str) else step)
        usage = TokenUsage(
            estimate_tokens(instructions, items, tools), tokens(json.dumps(output, ensure_ascii=False))
        )
        return ModelResponse((output,), usage=usage)


async def seed_demo(store: SessionStore, manager: SessionManager, user_id: str) -> None:
    """Generate example turns through the same runtime, persistence and trace pipeline."""
    if store.list_sessions(user_id):
        return
    for title, question in [
        ("周报撰写与整理", REPORT), ("出差补贴计算", ALLOWANCE), ("上海天气与出行提醒", UMBRELLA),
    ]:
        session = store.create_session(user_id, title)
        result = await manager.chat(user_id, session.id, question)
        if result.status != RunStatus.COMPLETED:
            raise RuntimeError(f"演示会话初始化失败：{title}")
