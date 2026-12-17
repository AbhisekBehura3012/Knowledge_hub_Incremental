"""Database connection and schema initialization for claims and audit persistence."""

import sqlite3
from pathlib import Path

from src.config import settings


def get_connection(db_path=None):
    """Open a SQLite connection and ensure report and audit tables exist."""
    target = Path(db_path or settings.CLAIMS_DB_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    with conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS claim_reports (
                report_id TEXT NOT NULL, report_version INTEGER NOT NULL, claim_id TEXT NOT NULL,
                report_status TEXT NOT NULL, is_demo INTEGER NOT NULL DEFAULT 1,
                payload_json TEXT NOT NULL, updated_at TEXT NOT NULL,
                PRIMARY KEY (report_id, report_version)
            );
            CREATE TABLE IF NOT EXISTS reviewer_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, report_id TEXT NOT NULL,
                report_version INTEGER NOT NULL, claim_id TEXT NOT NULL, decision TEXT NOT NULL,
                comments TEXT NOT NULL, reviewer_id TEXT NOT NULL,
                is_demo INTEGER NOT NULL DEFAULT 1, decided_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS report_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT, report_id TEXT NOT NULL,
                report_version INTEGER NOT NULL, claim_id TEXT NOT NULL, actor TEXT NOT NULL,
                action TEXT NOT NULL, comments TEXT NOT NULL,
                is_demo INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL,
                customer_id TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chat_threads (
                thread_id TEXT PRIMARY KEY,
                owner_username TEXT NOT NULL,
                customer_id TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS report_workflows (
                report_id TEXT PRIMARY KEY,
                report_version INTEGER NOT NULL,
                thread_id TEXT NOT NULL UNIQUE,
                workflow_status TEXT NOT NULL,
                claim_id TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
    return conn
