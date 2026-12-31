"""Chat in a persistent local session or inspect its history with python -m app."""

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

import httpx
from openai import AsyncOpenAI

from app.agent.models import FinalAnswer
from app.agent.runtime import AgentRuntime
from app.llm.openai_client import DEFAULT_MODEL, OpenAIAdapter
from app.session.manager import SessionManager
from app.storage.sessions import SessionError, SessionStore
from app.tools.base import ToolError
from app.tools.builtins import create_registry

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "agent.sqlite3"
USER_ID = "local"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m app", description="在本地会话中聊天并保存历史。")
    parser.add_argument("--session", metavar="ID", help="会话 ID，默认取 MINI_AGENT_SESSION_ID 或 default")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--new", action="store_true", help="创建会话并输出新 ID")
    actions.add_argument("--sessions", action="store_true", help="列出会话 ID 和标题")
    actions.add_argument("--history", action="store_true", help="查看所选会话的消息和工具记录")
    parser.add_argument("question", metavar="消息", nargs="*")
    args = parser.parse_args()
    if args.session is not None and (args.new or args.sessions):
        parser.error("--session 仅用于聊天或查看历史")
    if args.session is None:
        args.session = os.getenv("MINI_AGENT_SESSION_ID") or "default"
    args.session = args.session.strip()
    args.question = " ".join(args.question).strip()
    if args.new or args.sessions or args.history:
        if args.question:
            parser.error("管理会话时请勿同时发送消息")
    elif not args.question:
        parser.error('请输入消息，例如 python -m app "你好"')
    if not args.session and not (args.new or args.sessions):
        parser.error("会话 ID 不能为空")
    return args


def _history(store: SessionStore, session_id: str) -> None:
    messages = store.history(USER_ID, session_id)
    if not messages:
        print("暂无消息。")
    for message in messages:
        status = "" if message.status == "completed" else f" [{message.status}]"
        if message.role == "tool":
            label, text = f"工具结果 {message.tool_name}", message.content
        elif message.tool_name:
            label = f"工具调用 {message.tool_name}"
            text = json.dumps(message.tool_arguments, ensure_ascii=False)
        else:
            label = "用户" if message.role == "user" else "助手"
            text = message.content
        print(f"{message.seq}. {label}{status}  {text}")


async def _chat(store: SessionStore, session_id: str, question: str) -> None:
    title = " ".join(question.split())[:32]
    session = store.ensure_session(USER_ID, session_id, title=title)
    async with AsyncOpenAI() as client, httpx.AsyncClient(timeout=5) as weather_client:
        adapter = OpenAIAdapter(client, model=os.getenv("OPENAI_MODEL") or DEFAULT_MODEL)
        try:
            registry = create_registry(weather_client, DB_PATH)
        except (ToolError, OSError, ValueError) as exc:
            raise SystemExit("工具初始化失败，请检查模拟知识库文件和待办数据库的读写权限。") from exc
        manager = SessionManager(store, AgentRuntime(adapter), registry)
        result = await manager.chat(USER_ID, session.id, question)
    if not isinstance(result.decision, FinalAnswer):
        raise SystemExit(f"请求未完成（{result.status}）{result.error or ''}")
    print(result.decision.text)


async def main() -> None:
    args = _arguments()
    if args.question and not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("请先设置 OPENAI_API_KEY。离线验证可运行 uv run pytest -q。")
    try:
        store = SessionStore(DB_PATH)
        if args.new:
            print(store.create_session(USER_ID).id)
        elif args.sessions:
            sessions = store.list_sessions(USER_ID)
            if not sessions:
                print("暂无会话。")
            for session in sessions:
                print(f"{session.id}\t{session.title}")
        elif args.history:
            _history(store, args.session)
        else:
            await _chat(store, args.session, args.question)
    except SessionError as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    # On Windows redirected Python streams may otherwise use the legacy code page.
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    logging.basicConfig(format="%(message)s")
    logging.getLogger("app.tools.executor").setLevel(logging.INFO)
    asyncio.run(main())
