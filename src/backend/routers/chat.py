"""Helpdesk chat, HITL resume, and customer preference endpoints."""

from contextlib import closing
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, status
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from src.backend.deps import (
    create_anon_session_token,
    get_backend_state,
    get_current_user,
    require_roles,
    verify_anon_session_token,
)
from src.backend.schemas import ChatRequest, ChatResponse, PreferenceRequest, ResumeReviewRequest, UserInfo
from src.config import settings
from src.database import get_connection
from src.memory import (
    ConsoleObservabilityCallback,
    get_customer_preferences,
    save_customer_preference,
)
from src.tools.guardrails import verify_synthetic_dataset

router = APIRouter(prefix="/api", tags=["chat"])


def _serialize_interrupt(interrupt_obj):
    if interrupt_obj is None:
        return None
    if isinstance(interrupt_obj, (list, tuple)):
        return [getattr(item, "value", item) for item in interrupt_obj]
    return getattr(interrupt_obj, "value", interrupt_obj)


def _check_and_register_thread(thread_id: str, user: UserInfo, db_path=None, create_if_missing: bool = False):
    """Enforce thread ownership for customers so they cannot access another user's thread."""
    with closing(get_connection(db_path)) as conn, conn:
        row = conn.execute(
            "SELECT owner_username, customer_id FROM chat_threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        if row:
            if user.role == "customer":
                if row["owner_username"] != user.username and row["customer_id"] != user.customer_id:
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="You are not authorized to access this conversation thread.",
                    )
            return
        if create_if_missing:
            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "INSERT INTO chat_threads (thread_id, owner_username, customer_id, created_at) VALUES (?, ?, ?, ?)",
                (thread_id, user.username, user.customer_id, now),
            )


def _check_checkpoint_ownership(state: dict, user: UserInfo):
    """Secondary check against LangGraph checkpointed customer_id."""
    if user.role == "customer":
        state_cid = state.get("customer_id")
        if state_cid and user.customer_id and state_cid != user.customer_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You are not authorized to access this conversation thread.",
            )


@router.post("/chat", response_model=ChatResponse)
def chat_turn(
    payload: ChatRequest,
    current_user: UserInfo = Depends(get_current_user),
    backend: dict = Depends(get_backend_state),
):
    if not settings.GOOGLE_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GOOGLE_API_KEY is not configured in .env.",
        )

    if current_user.role == "customer":
        if not current_user.customer_id:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Customer account is missing customer_id.")
        if payload.customer_id and payload.customer_id != current_user.customer_id:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Customers can only query their own customer_id.")
        customer_id = current_user.customer_id
    else:
        customer_id = payload.customer_id or current_user.customer_id or "CUST-001"

    _check_and_register_thread(payload.thread_id, current_user, db_path=backend["db_path"], create_if_missing=True)

    existing_snapshot = backend["graph"].get_state({"configurable": {"thread_id": payload.thread_id}})
    if existing_snapshot and existing_snapshot.values:
        _check_checkpoint_ownership(existing_snapshot.values, current_user)

    callback = ConsoleObservabilityCallback()
    config = {"configurable": {"thread_id": payload.thread_id}, "callbacks": [callback]}
    graph_payload = {
        "user_message": payload.message,
        "customer_id": customer_id,
        "thread_id": payload.thread_id,
        "user_role": current_user.role,
        "long_term_memory": get_customer_preferences(backend["store"], customer_id),
        "intent": None,
        "completed_agents": [],
        "supervisor_steps": 0,
        "messages": [HumanMessage(content=payload.message)],
    }

    interrupted = False
    interrupt_info = None
    for update in backend["graph"].stream(graph_payload, config=config, stream_mode="updates"):
        if "__interrupt__" in update:
            interrupted = True
            interrupt_info = _serialize_interrupt(update["__interrupt__"])

    snapshot = backend["graph"].get_state(config)
    state = snapshot.values if snapshot else {}
    final = state.get("final_answer")
    policy = state.get("policy_analysis")
    citations = list(final.citations) if final else (list(policy.citations) if policy else [])

    return ChatResponse(
        thread_id=payload.thread_id,
        interrupted=interrupted,
        interrupt_info=interrupt_info,
        subject=final.subject if final else None,
        message=final.message if final else None,
        citations=citations,
        requires_human_review=bool(final.requires_human_review) if final else interrupted,
        errors=list(state.get("errors", [])),
    )


@router.get("/chat/{thread_id}/history")
def chat_history(
    thread_id: str,
    current_user: UserInfo = Depends(get_current_user),
    backend: dict = Depends(get_backend_state),
):
    _check_and_register_thread(thread_id, current_user, db_path=backend["db_path"], create_if_missing=False)
    snapshot = backend["graph"].get_state({"configurable": {"thread_id": thread_id}})
    state = (snapshot.values or {}) if snapshot else {}
    _check_checkpoint_ownership(state, current_user)

    raw_messages = state.get("messages", [])
    messages = [
        {"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": m.content}
        for m in raw_messages
    ]
    return {
        "thread_id": thread_id,
        "messages": messages,
        "errors": list(state.get("errors", [])),
    }


@router.post("/chat/{thread_id}/resume", response_model=ChatResponse)
def resume_review(
    thread_id: str,
    payload: ResumeReviewRequest,
    current_user: UserInfo = Depends(require_roles("claim_officer", "reviewer")),
    backend: dict = Depends(get_backend_state),
):
    config = {"configurable": {"thread_id": thread_id}}
    resume_payload = {
        "decision": payload.decision,
        "reviewer_notes": payload.reviewer_notes,
        "evidence_reviewed": payload.evidence_reviewed,
        "authenticated_role": current_user.role,
    }
    if payload.claim_id:
        resume_payload["claim_id"] = payload.claim_id

    interrupted = False
    interrupt_info = None
    for update in backend["graph"].stream(Command(resume=resume_payload), config=config, stream_mode="updates"):
        if "__interrupt__" in update:
            interrupted = True
            interrupt_info = _serialize_interrupt(update["__interrupt__"])

    snapshot = backend["graph"].get_state(config)
    state = snapshot.values if snapshot else {}
    final = state.get("final_answer")
    citations = list(final.citations) if final else []

    return ChatResponse(
        thread_id=thread_id,
        interrupted=interrupted,
        interrupt_info=interrupt_info,
        subject=final.subject if final else None,
        message=final.message if final else None,
        citations=citations,
        requires_human_review=bool(final.requires_human_review) if final else interrupted,
        errors=list(state.get("errors", [])),
    )


@router.post("/chat/public/session")
def create_public_session():
    """Issue an isolated, signed anonymous session token for the Customer Dashboard."""
    session_id = f"anon-{uuid4().hex[:12]}"
    return {"session_id": session_id, "session_token": create_anon_session_token(session_id)}


@router.post("/chat/public", response_model=ChatResponse)
def public_policy_chat(
    payload: ChatRequest,
    x_anon_session: str | None = Header(default=None, alias="X-Anon-Session"),
    backend: dict = Depends(get_backend_state),
):
    """Answer general policy questions and approved synthetic claim lookups without login."""
    anon_session_id = verify_anon_session_token(x_anon_session or "")
    syn_check = verify_synthetic_dataset()
    if not syn_check.get("allowed"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=syn_check.get("message", "Synthetic dataset check failed."))

    if not settings.GOOGLE_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GOOGLE_API_KEY is not configured in .env.",
        )

    anon_thread = f"{anon_session_id}:{payload.thread_id}"
    callback = ConsoleObservabilityCallback()
    config = {"configurable": {"thread_id": anon_thread}, "callbacks": [callback]}
    graph_payload = {
        "user_message": payload.message,
        "customer_id": "ANON_DEMO",
        "thread_id": anon_thread,
        "user_role": "customer",
        "long_term_memory": {},
        "intent": None,
        "completed_agents": [],
        "supervisor_steps": 0,
        "messages": [HumanMessage(content=payload.message)],
    }

    for _ in backend["graph"].stream(graph_payload, config=config, stream_mode="updates"):
        pass

    snapshot = backend["graph"].get_state(config)
    state = snapshot.values if snapshot else {}
    final = state.get("final_answer")
    policy = state.get("policy_analysis")
    citations = list(final.citations) if final else (list(policy.citations) if policy else [])

    return ChatResponse(
        thread_id=payload.thread_id,
        interrupted=False,
        subject=final.subject if final else None,
        message=final.message if final else None,
        citations=citations,
        requires_human_review=False,
        errors=list(state.get("errors", [])),
    )


@router.get("/chat/public/{thread_id}/history")
def public_chat_history(
    thread_id: str,
    x_anon_session: str | None = Header(default=None, alias="X-Anon-Session"),
    backend: dict = Depends(get_backend_state),
):
    """Return conversation history for the caller's isolated anonymous session only."""
    anon_session_id = verify_anon_session_token(x_anon_session or "")
    anon_thread = f"{anon_session_id}:{thread_id}"
    snapshot = backend["graph"].get_state({"configurable": {"thread_id": anon_thread}})
    state = (snapshot.values or {}) if snapshot else {}
    raw_messages = state.get("messages", [])
    messages = [
        {"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": m.content}
        for m in raw_messages
    ]
    return {
        "thread_id": thread_id,
        "messages": messages,
        "errors": list(state.get("errors", [])),
    }


@router.get("/customers/{customer_id}/preferences")
def get_preferences(
    customer_id: str,
    current_user: UserInfo = Depends(get_current_user),
    backend: dict = Depends(get_backend_state),
):
    if current_user.role == "customer" and customer_id != current_user.customer_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cannot view another customer's preferences.")
    return {"customer_id": customer_id, "preferences": get_customer_preferences(backend["store"], customer_id)}


@router.put("/customers/{customer_id}/preferences")
def set_preference(
    customer_id: str,
    payload: PreferenceRequest,
    current_user: UserInfo = Depends(get_current_user),
    backend: dict = Depends(get_backend_state),
):
    if current_user.role == "customer" and customer_id != current_user.customer_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cannot modify another customer's preferences.")
    res = save_customer_preference(backend["store"], customer_id, payload.key, payload.value)
    if res.get("status") != "ok":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=res.get("message", "Invalid preference."))
    return res
