"""SQLite persistence for analysis cases.

The API still keeps a small in-memory cache for fast local access, but this
module is the durable source for result JSON and render paths. It stores only
paths and JSON metadata; image PNGs are rendered at analyze-time and served
from disk.
"""
import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    modality TEXT NOT NULL,
    input_path TEXT NOT NULL,
    result_json TEXT NOT NULL,
    render_paths_json TEXT NOT NULL,
    summary TEXT,
    summary_status TEXT NOT NULL DEFAULT 'not_requested',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db(db_path: str) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(SCHEMA)
        conn.commit()


def save_case(
    db_path: str,
    *,
    case_id: str,
    modality: str,
    input_path: str,
    result: dict[str, Any],
    render_paths: dict[str, Any],
) -> None:
    now = utc_now()
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO cases (
                case_id, modality, input_path, result_json, render_paths_json,
                summary, summary_status, created_at, updated_at
            )
            VALUES (
                :case_id, :modality, :input_path, :result_json, :render_paths_json,
                COALESCE((SELECT summary FROM cases WHERE case_id = :case_id), NULL),
                COALESCE((SELECT summary_status FROM cases WHERE case_id = :case_id), 'not_requested'),
                COALESCE((SELECT created_at FROM cases WHERE case_id = :case_id), :now),
                :now
            )
            """,
            {
                "case_id": case_id,
                "modality": modality,
                "input_path": input_path,
                "result_json": json.dumps(result),
                "render_paths_json": json.dumps(render_paths),
                "now": now,
            },
        )
        conn.commit()


def get_case(db_path: str, case_id: str) -> dict[str, Any] | None:
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
    if row is None:
        return None
    return {
        "case_id": row["case_id"],
        "modality": row["modality"],
        "input_path": row["input_path"],
        "result": json.loads(row["result_json"]),
        "render_paths": json.loads(row["render_paths_json"]),
        "summary": row["summary"],
        "summary_status": row["summary_status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def update_summary(db_path: str, case_id: str, summary: str | None, status: str) -> None:
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE cases SET summary = ?, summary_status = ?, updated_at = ? WHERE case_id = ?",
            (summary, status, utc_now(), case_id),
        )
        conn.commit()
