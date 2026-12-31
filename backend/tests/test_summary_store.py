import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from app.agent.models import FinalAnswer, RunResult, RunStatus, TokenUsage, ToolCall
from app.storage.sessions import SessionError, SessionStore


@pytest.fixture
def store(tmp_path):
    store = SessionStore(tmp_path / "agent.sqlite3")
    store.ensure_session("alice", "one", "计算")
    first = store.begin_run("alice", "one", "r1", "计算 12 × 8")
    call = ToolCall("calculator", {"expression": "12 * 8"}, "calc")
    store.record_tool(first, call, {"result": 96})
    store.finish_run(first, RunResult(RunStatus.COMPLETED, 2, TokenUsage(), FinalAnswer("96")))
    failed = store.begin_run("alice", "one", "r2", "未完成")
    store.finish_run(failed, RunResult(RunStatus.FAILED, 1, TokenUsage()))
    last = store.begin_run("alice", "one", "r3", "我叫小明")
    store.finish_run(last, RunResult(RunStatus.COMPLETED, 1, TokenUsage(), FinalAnswer("你好")))
    return store


def test_parallel_open_migrates_pre_summary_database_without_losing_messages(store):
    before = store.history("alice", "one")
    # Restore the phase-three schema, preserving its sessions, runs and messages.
    with closing(sqlite3.connect(store.path)) as db:
        db.execute("ALTER TABLE sessions DROP COLUMN summary")
        db.execute("ALTER TABLE sessions DROP COLUMN summary_until_seq")

    with ThreadPoolExecutor(max_workers=2) as pool:
        opened = list(pool.map(SessionStore, [store.path, store.path]))
    for connection in opened:
        session = connection.get_session("alice", "one")
        assert (session.title, session.summary, session.summary_until_seq) == ("计算", "", 0)
        assert connection.history("alice", "one") == before
    opened[0].save_summary("alice", "one", "结果为 96", 4, expected_seq=0)
    restored = SessionStore(store.path)
    assert restored.get_session("alice", "one").summary == "结果为 96"
    assert restored.history("alice", "one") == before
    assert restored.begin_run("alice", "one", "r1", "计算 12 × 8").decision == FinalAnswer("96")


def test_incremental_read_skips_covered_turns_and_excludes_failed_runs(store):
    before = store.history("alice", "one")
    store.save_summary("alice", "one", "结果为 96", 4, expected_seq=0)
    cursor = store.get_session("alice", "one").summary_until_seq
    assert cursor == 4
    assert store.history("alice", "one", after_seq=cursor) == before[4:]
    assert store.history("alice", "one", after_seq=cursor, completed_only=True) == before[5:]
    store.save_summary("alice", "one", "小明算得 96", 7, expected_seq=cursor)
    assert store.history("alice", "one", after_seq=7) == []
    assert store.history("alice", "one") == before


@pytest.mark.parametrize("seq", [1, 2, 3, 5, 6, 8, 999])
def test_summary_requires_a_completed_turn_boundary(store, seq):
    store.begin_run("alice", "one", "r4", "正在执行")
    with pytest.raises(SessionError):
        store.save_summary("alice", "one", "无效边界", seq, expected_seq=0)
    assert store.get_session("alice", "one").summary_until_seq == 0


@pytest.mark.parametrize(
    ("summary", "until", "expected"),
    [("过期写入", 7, 0), ("重复写入", 4, 4), (" \n ", 7, 4)],
)
def test_invalid_update_preserves_previous_summary_and_cursor(store, summary, until, expected):
    store.save_summary("alice", "one", "结果为 96", 4, expected_seq=0)
    with pytest.raises(SessionError):
        store.save_summary("alice", "one", summary, until, expected_seq=expected)
    session = store.get_session("alice", "one")
    assert (session.summary, session.summary_until_seq) == ("结果为 96", 4)


def test_summary_is_private_to_the_owning_user_and_session(store):
    second = store.create_session("alice")
    store.save_summary("alice", "one", "结果为 96", 4, expected_seq=0)
    with pytest.raises(SessionError):
        store.get_session("bob", "one")
    with pytest.raises(SessionError):
        store.save_summary("bob", "one", "覆盖", 7, expected_seq=4)
    with pytest.raises(SessionError):
        store.save_summary("alice", second.id, "其他会话的边界", 4, expected_seq=0)
    assert store.get_session("alice", second.id) == second
    assert store.get_session("alice", "one").summary == "结果为 96"
