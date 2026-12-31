"""Session, chat and execution endpoints shared by the web client and API tests."""

import asyncio
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from app.agent.models import FinalAnswer
from app.session.manager import SessionManager
from app.storage.sessions import Message, SessionStore


@dataclass(frozen=True)
class Services:
    store: SessionStore
    manager: SessionManager
    user_id: str
    model: str
    demo: bool


def _services(request: Request) -> Services:
    return request.app.state.services


Workspace = Annotated[Services, Depends(_services)]
router = APIRouter(prefix="/api")


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class NewSession(Input):
    title: str = Field(default="新会话", min_length=1, max_length=100)


class Chat(Input):
    message: str = Field(min_length=1, max_length=64_000)
    request_id: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_-]+$")


class SessionView(BaseModel):
    id: str
    title: str
    updated_at: str
    created_at: str
    summary_until_seq: int


class ChatView(BaseModel):
    run_id: str
    status: str
    answer: str | None
    error: str | None


class RunView(BaseModel):
    id: str
    session_id: str
    request_id: str
    status: str
    step_count: int
    input_tokens: int
    output_tokens: int
    error_message: str | None
    started_at: str
    finished_at: str | None
    duration_ms: float


class TraceView(BaseModel):
    id: int
    run_id: str
    step_index: int
    event_type: str
    tool_name: str | None
    status: str
    duration_ms: float | None
    details: dict[str, Any]
    created_at: str


@router.get("/config")
def config(workspace: Workspace):
    return {
        "model": workspace.model,
        "demo": workspace.demo,
        "tools": [spec.name for spec in workspace.manager.registry.specs()],
    }


@router.get("/sessions", response_model=list[SessionView])
def list_sessions(workspace: Workspace):
    return workspace.store.list_sessions(workspace.user_id)


@router.post("/sessions", status_code=201, response_model=SessionView)
def create_session(workspace: Workspace, payload: NewSession = NewSession()):
    return workspace.store.create_session(workspace.user_id, title=payload.title)


@router.get("/sessions/{session_id}", response_model=SessionView)
def get_session(workspace: Workspace, session_id: str):
    return workspace.store.get_session(workspace.user_id, session_id)


@router.get("/sessions/{session_id}/messages")
def messages(workspace: Workspace, session_id: str) -> list[Message]:
    return workspace.store.history(workspace.user_id, session_id)


@router.post("/sessions/{session_id}/chat", response_model=ChatView)
async def chat(workspace: Workspace, session_id: str, payload: Chat):
    result = await workspace.manager.chat(
        workspace.user_id, session_id, payload.message, request_id=payload.request_id,
    )
    run = await asyncio.to_thread(
        workspace.store.get_run_by_request, workspace.user_id, session_id, payload.request_id,
    )
    return ChatView(
        run_id=run["id"],
        status=result.status,
        answer=result.decision.text if isinstance(result.decision, FinalAnswer) else None,
        error=run["error_message"],
    )


@router.get("/sessions/{session_id}/requests/{request_id}", response_model=RunView)
def run_for_request(workspace: Workspace, session_id: str, request_id: str):
    return workspace.store.get_run_by_request(workspace.user_id, session_id, request_id)


@router.get("/runs/{run_id}", response_model=RunView)
def get_run(workspace: Workspace, run_id: str):
    return workspace.store.get_run(workspace.user_id, run_id)


@router.get("/runs/{run_id}/traces", response_model=list[TraceView])
def traces(workspace: Workspace, run_id: str):
    return workspace.store.traces(workspace.user_id, run_id)
