"""Authentication, authorization, and application state dependencies."""

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Callable

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.backend.schemas import UserInfo

_TOKEN_TTL_SECONDS = 60 * 60 * 12  # 12 hours
_bearer_scheme = HTTPBearer(auto_error=False)


def validate_auth_secret() -> bytes:
    """Require a configured AUTH_SECRET_KEY before signing or verifying tokens."""
    secret = os.getenv("AUTH_SECRET_KEY", "").strip()
    if not secret:
        raise RuntimeError("AUTH_SECRET_KEY must be configured in .env or environment before starting the backend.")
    return secret.encode("utf-8")


def _get_secret() -> bytes:
    return validate_auth_secret()


def _b64_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def create_access_token(user: dict, ttl_seconds: int = _TOKEN_TTL_SECONDS) -> str:
    """Create an HMAC-SHA256 signed bearer token containing user identity and role."""
    payload = {
        "username": user["username"],
        "role": user["role"],
        "customer_id": user.get("customer_id"),
        "exp": int(time.time()) + ttl_seconds,
    }
    payload_b64 = _b64_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig = hmac.new(_get_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64_encode(sig)}"


def verify_access_token(token: str) -> UserInfo:
    """Validate token signature and expiration, returning UserInfo."""
    if "." not in token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token format.")
    payload_b64, sig_b64 = token.split(".", 1)
    expected_sig = _b64_encode(hmac.new(_get_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(sig_b64, expected_sig):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token signature.")

    try:
        payload = json.loads(_b64_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed token payload.") from exc

    if int(payload.get("exp", 0)) < int(time.time()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token has expired.")

    return UserInfo(
        username=payload["username"],
        role=payload["role"],
        customer_id=payload.get("customer_id"),
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> UserInfo:
    if credentials is None or not credentials.credentials:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required.")
    return verify_access_token(credentials.credentials)


def require_roles(*allowed_roles: str) -> Callable[[UserInfo], UserInfo]:
    def _dependency(user: UserInfo = Depends(get_current_user)) -> UserInfo:
        if user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role}' is not authorized for this action.",
            )
        return user

    return _dependency


def get_backend_state(request: Request) -> dict:
    """Return initialized graphs, store, and db_path from FastAPI app.state."""
    return {
        "graph": request.app.state.graph,
        "report_graph": request.app.state.report_graph,
        "store": request.app.state.store,
        "checkpointer": request.app.state.checkpointer,
        "db_path": getattr(request.app.state, "db_path", None),
    }


def create_anon_session_token(session_id: str, ttl_seconds: int = _TOKEN_TTL_SECONDS) -> str:
    """Create a signed token binding an anonymous browser session to its isolated session_id."""
    payload = {"anon_session_id": session_id, "exp": int(time.time()) + ttl_seconds}
    payload_b64 = _b64_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig = hmac.new(_get_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64_encode(sig)}"


def verify_anon_session_token(token: str) -> str:
    """Validate an anonymous session token and return its bound session_id."""
    if not token or "." not in token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Valid anonymous session token required.")
    payload_b64, sig_b64 = token.split(".", 1)
    expected_sig = _b64_encode(hmac.new(_get_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(sig_b64, expected_sig):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid anonymous session token.")
    try:
        payload = json.loads(_b64_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed anonymous session token.") from exc
    if int(payload.get("exp", 0)) < int(time.time()) or not payload.get("anon_session_id"):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Anonymous session token expired.")
    return str(payload["anon_session_id"])
