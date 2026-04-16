"""
db/models.py — SQLite schema definitions and async database helpers.

Tables
------
jobs            : tracks a batch-upload job (one row per /api/upload call)
job_files       : per-file status within a job
chat_sessions   : logical conversation sessions
messages        : individual user / assistant turns within a session

All DDL is idempotent (CREATE TABLE IF NOT EXISTS) so this module can be
called on every startup safely.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

from config import get_settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------

_DDL_JOBS = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id      TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    total       INTEGER NOT NULL DEFAULT 0,
    processed   INTEGER NOT NULL DEFAULT 0,
    failed      INTEGER NOT NULL DEFAULT 0,
    status      TEXT NOT NULL DEFAULT 'pending',
    -- status: pending | processing | done | error
    upload_dir  TEXT NOT NULL
);
"""

_DDL_JOB_FILES = """
CREATE TABLE IF NOT EXISTS job_files (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id      TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    filename    TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'pending',
    -- status: pending | processing | done | error
    error_msg   TEXT,
    pages       INTEGER,
    chunks      INTEGER,
    ocr_pages   INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
"""

_DDL_JOB_FILES_IDX = """
CREATE INDEX IF NOT EXISTS idx_job_files_job_id ON job_files(job_id);
"""

_DDL_CHAT_SESSIONS = """
CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id  TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    title       TEXT             -- optional human-readable label
);
"""

_DDL_MESSAGES = """
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
    role        TEXT NOT NULL,   -- 'user' | 'assistant'
    content     TEXT NOT NULL,
    sources     TEXT,            -- JSON array of source filenames
    created_at  TEXT NOT NULL
);
"""

_DDL_MESSAGES_IDX = """
CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id);
"""

_ALL_DDL: list[str] = [
    _DDL_JOBS,
    _DDL_JOB_FILES,
    _DDL_JOB_FILES_IDX,
    _DDL_CHAT_SESSIONS,
    _DDL_MESSAGES,
    _DDL_MESSAGES_IDX,
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    """Return current UTC time as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Database lifecycle
# ---------------------------------------------------------------------------

async def init_db() -> None:
    """
    Create all tables if they don't exist.

    Called once from FastAPI's startup event handler.
    """
    db_path: Path = get_settings().db_file
    db_path.parent.mkdir(parents=True, exist_ok=True)

    async with aiosqlite.connect(db_path) as db:
        # Enable WAL mode for better concurrent read/write performance
        await db.execute("PRAGMA journal_mode=WAL;")
        await db.execute("PRAGMA foreign_keys=ON;")
        for ddl in _ALL_DDL:
            await db.execute(ddl)
        await db.commit()

    logger.info("Database initialised at %s", db_path)


def get_db_path() -> Path:
    return get_settings().db_file


# ---------------------------------------------------------------------------
# Job helpers
# ---------------------------------------------------------------------------

async def create_job(job_id: str, upload_dir: Path, file_count: int) -> dict[str, Any]:
    """Insert a new job row and return it as a dict."""
    now = _now_iso()
    async with aiosqlite.connect(get_db_path()) as db:
        await db.execute("PRAGMA foreign_keys=ON;")
        await db.execute(
            """
            INSERT INTO jobs (job_id, created_at, updated_at, total, status, upload_dir)
            VALUES (?, ?, ?, ?, 'pending', ?)
            """,
            (job_id, now, now, file_count, str(upload_dir)),
        )
        await db.commit()

    logger.info("Job %s created with %d files", job_id, file_count)
    return {
        "job_id": job_id,
        "created_at": now,
        "total": file_count,
        "processed": 0,
        "failed": 0,
        "status": "pending",
        "upload_dir": str(upload_dir),
    }


async def add_job_files(job_id: str, filenames: list[str]) -> None:
    """Bulk-insert one row per file into job_files."""
    now = _now_iso()
    rows = [
        (job_id, filename, "pending", now, now)
        for filename in filenames
    ]
    async with aiosqlite.connect(get_db_path()) as db:
        await db.execute("PRAGMA foreign_keys=ON;")
        await db.executemany(
            """
            INSERT INTO job_files (job_id, filename, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            rows,
        )
        await db.commit()


async def update_job_file(
    job_id: str,
    filename: str,
    *,
    status: str,
    error_msg: str | None = None,
    pages: int | None = None,
    chunks: int | None = None,
    ocr_pages: int = 0,
) -> None:
    """Update the per-file status row and roll up counts in the parent job."""
    now = _now_iso()
    async with aiosqlite.connect(get_db_path()) as db:
        await db.execute("PRAGMA foreign_keys=ON;")
        await db.execute(
            """
            UPDATE job_files
            SET status=?, error_msg=?, pages=?, chunks=?, ocr_pages=?,
                updated_at=?
            WHERE job_id=? AND filename=?
            """,
            (status, error_msg, pages, chunks, ocr_pages, now, job_id, filename),
        )

        # Roll up aggregates in the parent job row
        if status == "done":
            await db.execute(
                "UPDATE jobs SET processed=processed+1, updated_at=? WHERE job_id=?",
                (now, job_id),
            )
        elif status == "error":
            await db.execute(
                "UPDATE jobs SET failed=failed+1, updated_at=? WHERE job_id=?",
                (now, job_id),
            )

        await db.commit()


async def set_job_status(job_id: str, status: str) -> None:
    """Set the top-level job status (e.g. 'processing', 'done', 'error')."""
    async with aiosqlite.connect(get_db_path()) as db:
        await db.execute(
            "UPDATE jobs SET status=?, updated_at=? WHERE job_id=?",
            (status, _now_iso(), job_id),
        )
        await db.commit()


async def get_job_status(job_id: str) -> dict[str, Any] | None:
    """Return full job status including per-file errors."""
    async with aiosqlite.connect(get_db_path()) as db:
        db.row_factory = aiosqlite.Row

        # Job summary
        async with db.execute(
            "SELECT * FROM jobs WHERE job_id=?", (job_id,)
        ) as cur:
            row = await cur.fetchone()

        if row is None:
            return None

        job = dict(row)

        # Collect error files
        async with db.execute(
            """
            SELECT filename, error_msg FROM job_files
            WHERE job_id=? AND status='error'
            """,
            (job_id,),
        ) as cur:
            errors = [
                {"filename": r["filename"], "error": r["error_msg"]}
                async for r in cur
            ]

        job["errors"] = errors
        return job


# ---------------------------------------------------------------------------
# Chat session helpers
# ---------------------------------------------------------------------------

async def get_or_create_session(session_id: str) -> dict[str, Any]:
    """Return existing session or create a new one."""
    now = _now_iso()
    async with aiosqlite.connect(get_db_path()) as db:
        db.row_factory = aiosqlite.Row
        await db.execute("PRAGMA foreign_keys=ON;")

        async with db.execute(
            "SELECT * FROM chat_sessions WHERE session_id=?", (session_id,)
        ) as cur:
            row = await cur.fetchone()

        if row:
            return dict(row)

        # Create new session
        await db.execute(
            "INSERT INTO chat_sessions (session_id, created_at, updated_at) VALUES (?,?,?)",
            (session_id, now, now),
        )
        await db.commit()
        logger.info("Created new chat session %s", session_id)
        return {"session_id": session_id, "created_at": now, "updated_at": now}


async def append_message(
    session_id: str,
    role: str,
    content: str,
    sources: list[str] | None = None,
) -> int:
    """Insert a message and return its row id."""
    now = _now_iso()
    sources_json = json.dumps(sources) if sources else None

    async with aiosqlite.connect(get_db_path()) as db:
        await db.execute("PRAGMA foreign_keys=ON;")
        # Ensure session exists
        await get_or_create_session(session_id)

        cursor = await db.execute(
            """
            INSERT INTO messages (session_id, role, content, sources, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, role, content, sources_json, now),
        )
        await db.execute(
            "UPDATE chat_sessions SET updated_at=? WHERE session_id=?",
            (now, session_id),
        )
        await db.commit()
        row_id: int = cursor.lastrowid  # type: ignore[assignment]

    return row_id


async def get_chat_history(
    session_id: str, limit: int | None = None
) -> list[dict[str, Any]]:
    """
    Return messages for a session ordered oldest-first.

    If limit is set, returns the *last* N messages (most recent window).
    """
    max_hist = limit or get_settings().max_chat_history

    async with aiosqlite.connect(get_db_path()) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            """
            SELECT id, role, content, sources, created_at
            FROM (
                SELECT id, role, content, sources, created_at
                FROM messages
                WHERE session_id=?
                ORDER BY id DESC
                LIMIT ?
            ) ORDER BY id ASC
            """,
            (session_id, max_hist),
        ) as cur:
            rows = await cur.fetchall()

    messages = []
    for r in rows:
        m = dict(r)
        m["sources"] = json.loads(m["sources"]) if m["sources"] else []
        messages.append(m)

    return messages


async def trim_chat_history(session_id: str, keep_last: int) -> None:
    """Delete older messages beyond the keep_last window."""
    async with aiosqlite.connect(get_db_path()) as db:
        await db.execute(
            """
            DELETE FROM messages
            WHERE session_id=? AND id NOT IN (
                SELECT id FROM messages
                WHERE session_id=?
                ORDER BY id DESC
                LIMIT ?
            )
            """,
            (session_id, session_id, keep_last),
        )
        await db.commit()


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import asyncio

    async def _smoke_test() -> None:
        import tempfile, os

        # Point DB at a temp file for this test
        os.environ.setdefault("DB_PATH", "/tmp/test_orders.db")
        # Re-import settings to pick up env var (cache bypass)
        from importlib import reload
        import config as _cfg
        reload(_cfg)
        import db.models as _m
        reload(_m)

        await _m.init_db()
        print("✓ init_db()")

        job = await _m.create_job("job-001", Path("/tmp/uploads/job-001"), 3)
        print("✓ create_job →", job)

        await _m.add_job_files("job-001", ["a.pdf", "b.pdf", "c.pdf"])
        print("✓ add_job_files()")

        await _m.update_job_file("job-001", "a.pdf", status="done", pages=5, chunks=12)
        await _m.update_job_file("job-001", "b.pdf", status="error", error_msg="corrupted")
        print("✓ update_job_file()")

        status = await _m.get_job_status("job-001")
        print("✓ get_job_status →", status)

        await _m.get_or_create_session("sess-abc")
        await _m.append_message("sess-abc", "user", "Hello", sources=[])
        await _m.append_message("sess-abc", "assistant", "Hi there!", sources=["order_001.pdf"])
        hist = await _m.get_chat_history("sess-abc")
        print("✓ get_chat_history →", hist)

        print("\nAll smoke tests passed ✓")

    asyncio.run(_smoke_test())
