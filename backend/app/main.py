"""Run locally with uv run uvicorn app.main:app --host 127.0.0.1."""

import os
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from openai import AsyncOpenAI
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.agent.runtime import AgentRuntime
from app.api.routes import Services, router
from app.llm.base import LLMAdapter
from app.llm.openai_client import DEFAULT_MODEL, OpenAIAdapter
from app.session.manager import SessionManager
from app.storage.sessions import RequestConflict, SessionError, SessionNotFound, SessionStore
from app.tools.builtins import create_registry

BACKEND = Path(__file__).resolve().parents[1]
DIST = BACKEND.parent / "frontend" / "dist"


def create_app(
    db_path: Path | None = None,
    llm: LLMAdapter | None = None,
    user_id: str = "local",
    *,
    dist: Path = DIST,
) -> FastAPI:
    """Identity and provider credentials are bound by the host, never by browser input."""
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with AsyncExitStack() as stack:
            demo = llm is None and not os.getenv("OPENAI_API_KEY")
            path = db_path or BACKEND / "data" / ("demo.sqlite3" if demo else "agent.sqlite3")
            store = SessionStore(path)
            weather_client = await stack.enter_async_context(httpx.AsyncClient(timeout=5))
            if llm is not None:
                adapter = llm
            elif demo:
                from app.llm.demo import DemoAdapter, DemoWeatherTool, seed_demo

                adapter = DemoAdapter()
            else:
                client = await stack.enter_async_context(AsyncOpenAI())
                adapter = OpenAIAdapter(client, model=os.getenv("OPENAI_MODEL") or DEFAULT_MODEL)
            registry = create_registry(weather_client, path, weather=DemoWeatherTool() if demo else None)
            manager = SessionManager(store, AgentRuntime(adapter), registry)
            model = "本地演示" if demo else getattr(adapter, "model", type(adapter).__name__)
            app.state.services = Services(store, manager, user_id, model, demo)
            if demo:
                await seed_demo(store, manager, user_id)
            yield

    app = FastAPI(title="Mini Agent", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
    app.include_router(router)

    @app.exception_handler(SessionError)
    async def session_error(request: Request, exc: SessionError):
        if isinstance(exc, SessionNotFound):
            return JSONResponse({"detail": "未找到会话或执行记录。"}, status_code=404)
        if isinstance(exc, RequestConflict):
            return JSONResponse({"detail": "该请求 ID 已用于另一条消息。"}, status_code=409)
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # FastAPI's default error body can echo rejected prompt text or credentials.
        return JSONResponse({"detail": "请求参数无效，请检查消息、请求 ID 或会话标题。"}, status_code=422)

    @app.get("/", include_in_schema=False)
    @app.get("/chat/{session_id}", include_in_schema=False)
    def index():
        if not (dist / "index.html").is_file():
            raise HTTPException(503, "请先在 frontend 目录运行 npm run build。")
        return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/favicon.svg", include_in_schema=False)
    def favicon():
        if not (dist / "favicon.svg").is_file():
            raise HTTPException(404)
        return FileResponse(dist / "favicon.svg", media_type="image/svg+xml")

    if (dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")
    return app


app = create_app()
