"""Simple SQLite user registration and authentication with PBKDF2 password hashing."""

import hashlib
import hmac
import secrets
from contextlib import closing
from datetime import datetime, timezone

from src.database.database import get_connection


def _hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return f"{salt}${dk.hex()}"


def _verify_password(password, stored_hash):
    if "$" not in stored_hash:
        return False
    salt, _ = stored_hash.split("$", 1)
    return hmac.compare_digest(_hash_password(password, salt), stored_hash)


def ensure_default_staff(db_path=None):
    """Seed demo staff accounts if missing so all 3 dashboards can be tested."""
    defaults = [
        ("officer1", "Officer@123", "claim_officer", None),
        ("reviewer1", "Reviewer@123", "reviewer", None),
    ]
    now = datetime.now(timezone.utc).isoformat()
    with closing(get_connection(db_path)) as conn, conn:
        for uname, pwd, role, cid in defaults:
            exists = conn.execute("SELECT 1 FROM users WHERE username = ?", (uname,)).fetchone()
            if not exists:
                conn.execute(
                    "INSERT INTO users (username, password_hash, role, customer_id, created_at) VALUES (?, ?, ?, ?, ?)",
                    (uname, _hash_password(pwd), role, cid, now),
                )


def register_customer(username, password, customer_id="CUST-001", db_path=None):
    """Register a new customer account (never allows self-registration as officer/reviewer)."""
    uname = (username or "").strip().lower()
    cid = (customer_id or "").strip().upper() or "CUST-001"
    if len(uname) < 3:
        return {"status": "error", "message": "Username must be at least 3 characters."}
    if len(password or "") < 6:
        return {"status": "error", "message": "Password must be at least 6 characters."}

    now = datetime.now(timezone.utc).isoformat()
    with closing(get_connection(db_path)) as conn, conn:
        if conn.execute("SELECT 1 FROM users WHERE username = ?", (uname,)).fetchone():
            return {"status": "error", "message": f"Username '{uname}' is already registered."}
        conn.execute(
            "INSERT INTO users (username, password_hash, role, customer_id, created_at) VALUES (?, ?, 'customer', ?, ?)",
            (uname, _hash_password(password), cid, now),
        )
    return {"status": "ok", "username": uname, "role": "customer", "customer_id": cid}


def authenticate_user(username, password, db_path=None):
    """Verify username and password against SQLite users table."""
    ensure_default_staff(db_path=db_path)
    uname = (username or "").strip().lower()
    with closing(get_connection(db_path)) as conn:
        row = conn.execute(
            "SELECT username, password_hash, role, customer_id FROM users WHERE username = ?",
            (uname,),
        ).fetchone()
    if not row or not _verify_password(password or "", row["password_hash"]):
        return {"status": "error", "message": "Invalid username or password."}
    return {
        "status": "ok",
        "user": {"username": row["username"], "role": row["role"], "customer_id": row["customer_id"]},
    }
