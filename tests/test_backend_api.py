"""Integration tests for the KnowledgeHub FastAPI backend and Streamlit frontend."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from main import get_sqlite_checkpointer
from src.agents.schemas import ClaimReport, FinalResponse
from src.backend.app import create_app
from src.memory import create_memory_store, save_report
from src.workflows import build_graph
from src.workflows.report_graph import build_report_workflow
from tests.conftest import MockGeminiLLM, default_mock_handler


class _FakeGraph:
    """Minimal in-memory graph stub for testing FastAPI chat & HITL endpoints."""

    def __init__(self):
        self._threads = {}

    def stream(self, payload, config=None, stream_mode="updates"):
        thread_id = config["configurable"]["thread_id"]
        if isinstance(payload, dict):
            msg = payload["user_message"]
            cid = payload.get("customer_id")
            if "review" in msg.lower():
                self._threads[thread_id] = {
                    "customer_id": cid,
                    "messages": [payload["messages"][0]],
                    "final_answer": None,
                    "errors": [],
                }
                yield {"__interrupt__": [SimpleNamespace(value={"claim_id": "CLM-1004", "summary": "Needs officer review"})]}
                return

            final = FinalResponse(
                subject="Claim Status",
                message=f"Processed: {msg}",
                citations=["POLICY-2025"],
                requires_human_review=False,
            )
            self._threads[thread_id] = {
                "customer_id": cid,
                "messages": [payload["messages"][0], AIMessage(content=final.message)],
                "final_answer": final,
                "errors": [],
            }
            yield {"coordinator": {"final_answer": final}}
        else:
            resume = payload.resume
            final = FinalResponse(
                subject="Review Complete",
                message=f"Officer decision: {resume['decision']} ({resume['reviewer_notes']})",
                citations=[],
                requires_human_review=False,
            )
            prev = self._threads.get(thread_id, {"messages": [], "customer_id": None})
            self._threads[thread_id] = {
                "customer_id": prev.get("customer_id"),
                "messages": list(prev["messages"]) + [AIMessage(content=final.message)],
                "final_answer": final,
                "errors": [],
            }
            yield {"human_review": resume}

    def get_state(self, config):
        thread_id = config["configurable"]["thread_id"]
        return SimpleNamespace(values=self._threads.get(thread_id, {}))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_SECRET_KEY", "pytest-secret-key-for-hmac-signing-123456")
    cp_db = tmp_path / "checkpoints.db"
    cl_db = tmp_path / "claims.db"
    store = create_memory_store()
    mock_llm = MockGeminiLLM(default_mock_handler)
    with get_sqlite_checkpointer(db_path=cp_db) as checkpointer:
        rpt_graph = build_report_workflow(
            checkpointer=checkpointer,
            store=store,
            llm=mock_llm,
            db_path=cl_db,
        )
        app = create_app(
            checkpoints_db_path=cp_db,
            claims_db_path=cl_db,
            graph=_FakeGraph(),
            report_graph=rpt_graph,
            store=store,
        )
        with TestClient(app) as test_client:
            yield test_client


def _auth_header(client: TestClient, username: str, password: str) -> dict[str, str]:
    resp = client.post("/api/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def test_auth_secret_required_on_startup(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTH_SECRET_KEY", raising=False)
    app = create_app(
        checkpoints_db_path=tmp_path / "checkpoints.db",
        claims_db_path=tmp_path / "claims.db",
        graph=_FakeGraph(),
    )
    with pytest.raises(RuntimeError, match="AUTH_SECRET_KEY"):
        with TestClient(app):
            pass


def test_health_endpoint(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_auth_register_login_and_me(client: TestClient):
    reg = client.post(
        "/api/auth/register",
        json={"username": "alice_c", "password": "Password123", "customer_id": "CUST-001"},
    )
    assert reg.status_code == 201
    assert reg.json()["role"] == "customer"

    dup = client.post(
        "/api/auth/register",
        json={"username": "alice_c", "password": "Password123", "customer_id": "CUST-001"},
    )
    assert dup.status_code == 409

    bad = client.post("/api/auth/login", json={"username": "alice_c", "password": "wrong"})
    assert bad.status_code == 401

    headers = _auth_header(client, "alice_c", "Password123")
    me = client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["username"] == "alice_c"
    assert me.json()["customer_id"] == "CUST-001"


def test_claims_endpoints_and_customer_isolation(client: TestClient):
    officer_headers = _auth_header(client, "officer1", "Officer@123")
    all_claims = client.get("/api/claims", headers=officer_headers)
    assert all_claims.status_code == 200
    data = all_claims.json()
    assert data["count"] > 0

    first_id = data["claims"][0]["claim_id"]
    single = client.get(f"/api/claims/{first_id}", headers=officer_headers)
    assert single.status_code == 200
    assert single.json()["claim_id"] == first_id

    missing = client.get("/api/claims/CLM-9999", headers=officer_headers)
    assert missing.status_code == 404

    invalid = client.get("/api/claims/BAD-ID", headers=officer_headers)
    assert invalid.status_code == 400

    # Customer scoped to CUST-999 cannot view CUST-001's claim
    client.post(
        "/api/auth/register",
        json={"username": "other_cust", "password": "Password123", "customer_id": "CUST-999"},
    )
    other_headers = _auth_header(client, "other_cust", "Password123")
    cust_list = client.get("/api/claims", headers=other_headers)
    assert cust_list.status_code == 200
    assert cust_list.json()["count"] == 0
    assert client.get(f"/api/claims/{first_id}", headers=other_headers).status_code == 403


def test_customer_preferences_and_isolation(client: TestClient):
    client.post(
        "/api/auth/register",
        json={"username": "cust_pref", "password": "Password123", "customer_id": "CUST-001"},
    )
    headers = _auth_header(client, "cust_pref", "Password123")

    put_ok = client.put(
        "/api/customers/CUST-001/preferences",
        json={"key": "preferred_contact", "value": "email"},
        headers=headers,
    )
    assert put_ok.status_code == 200

    get_ok = client.get("/api/customers/CUST-001/preferences", headers=headers)
    assert get_ok.status_code == 200
    assert get_ok.json()["preferences"]["preferred_contact"] == "email"

    # Cannot access another customer's preferences
    assert client.get("/api/customers/CUST-002/preferences", headers=headers).status_code == 403
    assert (
        client.put(
            "/api/customers/CUST-002/preferences",
            json={"key": "preferred_contact", "value": "sms"},
            headers=headers,
        ).status_code
        == 403
    )

    put_bad = client.put(
        "/api/customers/CUST-001/preferences",
        json={"key": "secret_key", "value": "bad"},
        headers=headers,
    )
    assert put_bad.status_code == 400


def test_chat_hitl_and_thread_isolation(client: TestClient, monkeypatch):
    monkeypatch.setattr("src.backend.routers.chat.settings.GOOGLE_API_KEY", "test-key")
    client.post(
        "/api/auth/register",
        json={"username": "cust_a", "password": "Password123", "customer_id": "CUST-001"},
    )
    client.post(
        "/api/auth/register",
        json={"username": "cust_b", "password": "Password123", "customer_id": "CUST-002"},
    )
    cust_a_headers = _auth_header(client, "cust_a", "Password123")
    cust_b_headers = _auth_header(client, "cust_b", "Password123")
    officer_headers = _auth_header(client, "officer1", "Officer@123")

    # Customer A cannot spoof customer_id
    spoof = client.post(
        "/api/chat",
        json={"message": "Hello", "thread_id": "t-spoof", "customer_id": "CUST-002"},
        headers=cust_a_headers,
    )
    assert spoof.status_code == 403

    chat = client.post(
        "/api/chat",
        json={"message": "What is my claim status?", "thread_id": "t-1"},
        headers=cust_a_headers,
    )
    assert chat.status_code == 200
    assert chat.json()["interrupted"] is False
    assert "Processed:" in chat.json()["message"]

    history = client.get("/api/chat/t-1/history", headers=cust_a_headers)
    assert history.status_code == 200
    assert len(history.json()["messages"]) == 2

    # Customer B cannot read or post to Customer A's thread
    assert client.get("/api/chat/t-1/history", headers=cust_b_headers).status_code == 403
    assert (
        client.post(
            "/api/chat",
            json={"message": "Hijack thread", "thread_id": "t-1"},
            headers=cust_b_headers,
        ).status_code
        == 403
    )

    # Trigger HITL interrupt
    hitl = client.post(
        "/api/chat",
        json={"message": "Please review CLM-1004", "thread_id": "t-2"},
        headers=cust_a_headers,
    )
    assert hitl.status_code == 200
    assert hitl.json()["interrupted"] is True

    # Customer cannot resume HITL review
    forbidden = client.post(
        "/api/chat/t-2/resume",
        json={"decision": "approved", "reviewer_notes": "Trying to self-approve"},
        headers=cust_a_headers,
    )
    assert forbidden.status_code == 403

    # Officer can resume HITL review
    resumed = client.post(
        "/api/chat/t-2/resume",
        json={"decision": "approved", "reviewer_notes": "Verified repair estimate"},
        headers=officer_headers,
    )
    assert resumed.status_code == 200
    assert "Officer decision: approved" in resumed.json()["message"]


def test_reports_workflow_request_changes_and_max_cycles(client: TestClient):
    client.post(
        "/api/auth/register",
        json={"username": "cust_rpt", "password": "Password123", "customer_id": "CUST-001"},
    )
    cust_headers = _auth_header(client, "cust_rpt", "Password123")
    officer_headers = _auth_header(client, "officer1", "Officer@123")
    reviewer_headers = _auth_header(client, "reviewer1", "Reviewer@123")

    # Customer blocked from generating drafts
    assert (
        client.post("/api/reports/draft", json={"claim_id": "CLM-1001", "use_rag": False}, headers=cust_headers).status_code
        == 403
    )

    # Officer generates draft (pauses at LangGraph officer_review interrupt)
    draft_resp = client.post("/api/reports/draft", json={"claim_id": "CLM-1001", "use_rag": False}, headers=officer_headers)
    assert draft_resp.status_code == 200
    draft = draft_resp.json()
    assert draft["claim_id"] == "CLM-1001"
    assert draft["workflow_status"] == "officer_review"
    thread_id = draft["thread_id"]

    # Calling draft again reuses the same LangGraph thread_id
    draft_again = client.post("/api/reports/draft", json={"claim_id": "CLM-1001", "use_rag": False}, headers=officer_headers)
    assert draft_again.status_code == 200
    assert draft_again.json()["thread_id"] == thread_id

    # Invalid report ID returns 404
    assert client.get("/api/reports/RPT-NONEXISTENT", headers=officer_headers).status_code == 404

    # Officer submits v1
    submit_v1 = client.post(
        "/api/reports/submit",
        json={**draft, "report_version": 1, "officer_recommendation": "Approve repair", "officer_notes": "v1 notes"},
        headers=officer_headers,
    )
    assert submit_v1.status_code == 200
    assert submit_v1.json()["report_status"] == "submitted_for_review"

    # Officer cannot record reviewer decision
    officer_decide = client.post(
        f"/api/reports/{draft['report_id']}/decision",
        json={"report_version": 1, "claim_id": "CLM-1001", "decision": "approved", "comments": "Self approve"},
        headers=officer_headers,
    )
    assert officer_decide.status_code == 403

    # Reviewer requests changes on v1
    req_v1 = client.post(
        f"/api/reports/{draft['report_id']}/decision",
        json={"report_version": 1, "claim_id": "CLM-1001", "decision": "request_changes", "comments": "Need garage invoice"},
        headers=reviewer_headers,
    )
    assert req_v1.status_code == 200
    assert req_v1.json()["report"]["report_status"] == "changes_requested"

    # Resubmitting with wrong version (1 instead of 2) is rejected
    bad_ver = client.post(
        "/api/reports/submit",
        json={**draft, "report_version": 1, "officer_notes": "wrong version"},
        headers=officer_headers,
    )
    assert bad_ver.status_code == 400

    # Officer submits v2 -> Reviewer requests changes -> Officer submits v3
    assert (
        client.post(
            "/api/reports/submit",
            json={**draft, "report_version": 2, "officer_notes": "v2 notes"},
            headers=officer_headers,
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/reports/{draft['report_id']}/decision",
            json={"report_version": 2, "claim_id": "CLM-1001", "decision": "request_changes", "comments": "Add photos"},
            headers=reviewer_headers,
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/reports/submit",
            json={**draft, "report_version": 3, "officer_notes": "v3 notes"},
            headers=officer_headers,
        ).status_code
        == 200
    )

    # At MAX_REVIEW_CYCLES (3), request_changes is blocked
    max_cycle = client.post(
        f"/api/reports/{draft['report_id']}/decision",
        json={"report_version": 3, "claim_id": "CLM-1001", "decision": "request_changes", "comments": "One more"},
        headers=reviewer_headers,
    )
    assert max_cycle.status_code == 400

    # Reviewer approves v3
    rev_approve = client.post(
        f"/api/reports/{draft['report_id']}/decision",
        json={"report_version": 3, "claim_id": "CLM-1001", "decision": "approved", "comments": "All verified"},
        headers=reviewer_headers,
    )
    assert rev_approve.status_code == 200
    assert rev_approve.json()["report"]["report_status"] == "approved"

    # Duplicate decision blocked with 409
    dup_decide = client.post(
        f"/api/reports/{draft['report_id']}/decision",
        json={"report_version": 3, "claim_id": "CLM-1001", "decision": "rejected", "comments": "Changed mind"},
        headers=reviewer_headers,
    )
    assert dup_decide.status_code == 409

    # Audit trail recorded
    audit = client.get(f"/api/audit?report_id={draft['report_id']}", headers=reviewer_headers)
    assert audit.status_code == 200
    assert audit.json()["count"] >= 5


def test_report_workflow_rejection_and_legacy_missing_checkpoint(client: TestClient, tmp_path):
    officer_headers = _auth_header(client, "officer1", "Officer@123")
    reviewer_headers = _auth_header(client, "reviewer1", "Reviewer@123")

    # Rejection flow reaches END
    draft = client.post("/api/reports/draft", json={"claim_id": "CLM-1005", "use_rag": False}, headers=officer_headers).json()
    sub = client.post(
        "/api/reports/submit",
        json={**draft, "report_version": 1, "officer_notes": "Checking expired policy"},
        headers=officer_headers,
    )
    assert sub.status_code == 200
    assert sub.json()["workflow_status"] == "reviewer_review"

    rej = client.post(
        f"/api/reports/{draft['report_id']}/decision",
        json={"report_version": 1, "claim_id": "CLM-1005", "decision": "rejected", "comments": "Policy expired."},
        headers=reviewer_headers,
    )
    assert rej.status_code == 200
    assert rej.json()["report"]["report_status"] == "rejected"
    assert rej.json()["workflow_status"] == "rejected"

    # Legacy report without LangGraph checkpoint is preserved in list, but cannot be resumed
    cl_db = tmp_path / "claims.db"
    save_report(
        ClaimReport(
            report_id="RPT-CLM-1009",
            report_version=1,
            claim_id="CLM-1009",
            incident_summary="Legacy report",
            coverage_status="needs_review",
            report_status="submitted_for_review",
        ),
        actor="legacy_officer",
        db_path=cl_db,
    )
    listed = client.get("/api/reports", headers=reviewer_headers).json()["reports"]
    legacy = next(r for r in listed if r["report_id"] == "RPT-CLM-1009")
    assert legacy["has_checkpoint"] is False

    res = client.post(
        "/api/reports/RPT-CLM-1009/decision",
        json={"report_version": 1, "claim_id": "CLM-1009", "decision": "approved", "comments": "Try legacy"},
        headers=reviewer_headers,
    )
    assert res.status_code == 409


def test_report_workflow_survives_backend_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_SECRET_KEY", "pytest-restart-secret-123456")
    cp_db = tmp_path / "checkpoints.db"
    cl_db = tmp_path / "claims.db"
    mock_llm = MockGeminiLLM(default_mock_handler)

    # Boot 1: Officer generates draft & submits
    store1 = create_memory_store()
    with get_sqlite_checkpointer(db_path=cp_db) as cp1:
        g1 = build_report_workflow(checkpointer=cp1, store=store1, llm=mock_llm, db_path=cl_db)
        app1 = create_app(checkpoints_db_path=cp_db, claims_db_path=cl_db, graph=_FakeGraph(), report_graph=g1, store=store1)
        with TestClient(app1) as c1:
            off_h = _auth_header(c1, "officer1", "Officer@123")
            draft = c1.post("/api/reports/draft", json={"claim_id": "CLM-1004", "use_rag": False}, headers=off_h).json()
            sub = c1.post("/api/reports/submit", json={**draft, "report_version": 1, "officer_notes": "Before restart"}, headers=off_h)
            assert sub.status_code == 200

    # Boot 2 (simulated FastAPI restart): Reviewer loads report & approves
    store2 = create_memory_store()
    with get_sqlite_checkpointer(db_path=cp_db) as cp2:
        g2 = build_report_workflow(checkpointer=cp2, store=store2, llm=mock_llm, db_path=cl_db)
        app2 = create_app(checkpoints_db_path=cp_db, claims_db_path=cl_db, graph=_FakeGraph(), report_graph=g2, store=store2)
        with TestClient(app2) as c2:
            rev_h = _auth_header(c2, "reviewer1", "Reviewer@123")
            listed = c2.get("/api/reports", headers=rev_h).json()["reports"]
            rpt = next(r for r in listed if r["report_id"] == "RPT-CLM-1004")
            assert rpt["has_checkpoint"] is True
            assert rpt["workflow_status"] == "reviewer_review"

            dec = c2.post(
                "/api/reports/RPT-CLM-1004/decision",
                json={"report_version": 1, "claim_id": "CLM-1004", "decision": "approved", "comments": "Approved after restart"},
                headers=rev_h,
            )
            assert dec.status_code == 200
            assert dec.json()["report"]["report_status"] == "approved"


def test_frontend_has_no_direct_backend_imports():
    """Verify src/frontend/app.py does not import LangGraph, SQLite, or backend business modules."""
    app_path = Path(__file__).resolve().parents[1] / "src" / "frontend" / "app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"))
    forbidden_prefixes = ("main", "src.agents", "src.database", "src.memory", "src.retrieval", "src.workflows", "langchain", "langgraph", "sqlite3")
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    for mod in imported:
        assert not mod.startswith(forbidden_prefixes), f"Forbidden direct backend import in frontend: {mod}"


FRONTEND_APP = str(Path(__file__).resolve().parents[1] / "src" / "frontend" / "app.py")


def test_streamlit_apptest_backend_unavailable(monkeypatch):
    def _raise_conn(*args, **kwargs):
        raise requests.exceptions.ConnectionError("Connection refused")

    monkeypatch.setattr(requests, "request", _raise_conn)
    at = AppTest.from_file(FRONTEND_APP, default_timeout=15).run()
    assert any("Cannot reach KnowledgeHub API" in err.value for err in at.error)


def test_streamlit_apptest_end_to_end(client: TestClient, monkeypatch):
    """End-to-end Streamlit AppTest -> FastAPI TestClient across Customer, Officer, and Reviewer."""
    monkeypatch.setattr("src.backend.routers.chat.settings.GOOGLE_API_KEY", "test-key")

    def _bridge_request(method, url, json=None, params=None, headers=None, timeout=None):
        path = "/" + url.split("://", 1)[1].split("/", 1)[1] if "://" in url else url
        return client.request(method=method, url=path, json=json, params=params, headers=headers)

    monkeypatch.setattr(requests, "request", _bridge_request)

    # 1. Customer Dashboard opens directly without login for policy Q&A and synthetic claim lookup
    at = AppTest.from_file(FRONTEND_APP, default_timeout=15).run()
    assert at.chat_input[0] is not None
    at.chat_input[0].set_value("What does comprehensive cover?").run()
    assert any("Processed: What does comprehensive cover?" in m.markdown[0].value for m in at.chat_message if m.markdown)

    at.chat_input[0].set_value("Check CLM-1004").run()
    assert any("Processed: Check CLM-1004" in m.markdown[0].value for m in at.chat_message if m.markdown)

    # 2. Claim Officer Login -> Dashboard -> draft generation & report submission
    at_off = AppTest.from_file(FRONTEND_APP, default_timeout=15).run()
    at_off.radio[0].set_value("Claim Officer Login").run()
    at_off.text_input[0].set_value("officer1")
    at_off.text_input[1].set_value("Officer@123")
    at_off.button[0].click().run()
    assert "Signed in as **officer1**" in at_off.caption[0].value

    gen_btn = next(b for b in at_off.button if b.label == "Generate AI draft")
    gen_btn.click().run()
    sub_btn = next(b for b in at_off.button if b.label == "Submit report for review")
    sub_btn.click().run()
    assert any("Submitted" in s.value for s in at_off.success)

    # 3. Reviewer Login -> Dashboard -> approval
    at_rev = AppTest.from_file(FRONTEND_APP, default_timeout=15).run()
    at_rev.radio[0].set_value("Reviewer Login").run()
    at_rev.text_input[0].set_value("reviewer1")
    at_rev.text_input[1].set_value("Reviewer@123")
    at_rev.button[0].click().run()
    assert "Signed in as **reviewer1**" in at_rev.caption[0].value

    rev_comment = next(t for t in at_rev.text_area if t.label == "Mandatory reviewer comments")
    rev_comment.set_value("Approved via AppTest")
    approve_btn = next(b for b in at_rev.button if b.label == "Approve")
    approve_btn.click().run()
    assert any("Recorded 'approved'" in s.value for s in at_rev.success)


def test_public_synthetic_claim_lookup_isolation_and_guardrail(tmp_path, monkeypatch):
    """Test public CLM-1004 lookup, CLM-9999 invalid lookup, session isolation, and synthetic dataset guard."""
    monkeypatch.setenv("AUTH_SECRET_KEY", "pytest-public-secret-key-123456")
    monkeypatch.setattr("src.backend.routers.chat.settings.GOOGLE_API_KEY", "test-key")

    cp_db = tmp_path / "checkpoints.db"
    cl_db = tmp_path / "claims.db"
    store = create_memory_store()
    mock_llm = MockGeminiLLM(default_mock_handler)
    with get_sqlite_checkpointer(db_path=cp_db) as checkpointer:
        helpdesk_graph = build_graph(checkpointer=checkpointer, store=store, llm=mock_llm)
        rpt_graph = build_report_workflow(checkpointer=checkpointer, store=store, llm=mock_llm, db_path=cl_db)
        app = create_app(
            checkpoints_db_path=cp_db,
            claims_db_path=cl_db,
            graph=helpdesk_graph,
            report_graph=rpt_graph,
            store=store,
        )
        with TestClient(app) as client:
            # Missing session token is rejected
            assert client.post("/api/chat/public", json={"message": "Check CLM-1004", "thread_id": "pub-1"}).status_code == 401
            assert client.get("/api/chat/public/pub-1/history").status_code == 401

            # Session A queries CLM-1004 (synthetic demo claim) and CLM-9999 (unknown claim)
            s_a = client.post("/api/chat/public/session").json()["session_token"]
            headers_a = {"X-Anon-Session": s_a}

            r_1004 = client.post(
                "/api/chat/public",
                json={"message": "Check claim CLM-1004", "thread_id": "pub-1"},
                headers=headers_a,
            )
            assert r_1004.status_code == 200
            assert r_1004.json()["message"]

            r_9999 = client.post(
                "/api/chat/public",
                json={"message": "Check claim CLM-9999", "thread_id": "pub-2"},
                headers=headers_a,
            )
            assert r_9999.status_code == 200
            assert any("CLM-9999" in err for err in r_9999.json()["errors"])

            hist_a = client.get("/api/chat/public/pub-1/history", headers=headers_a)
            assert hist_a.status_code == 200
            assert len(hist_a.json()["messages"]) == 2

            # Session B guessing thread_id "pub-1" cannot see Session A's messages
            s_b = client.post("/api/chat/public/session").json()["session_token"]
            hist_b = client.get("/api/chat/public/pub-1/history", headers={"X-Anon-Session": s_b})
            assert hist_b.status_code == 200
            assert hist_b.json()["messages"] == []

            # Non-synthetic dataset (outside data/ or containing PII) is denied
            bad_claims = tmp_path / "real_claims.json"
            bad_claims.write_text('[{"claim_id": "CLM-1004", "email": "real@example.com"}]', encoding="utf-8")
            monkeypatch.setattr("src.tools.guardrails.settings.CLAIMS_PATH", bad_claims)
            denied = client.post(
                "/api/chat/public",
                json={"message": "Check claim CLM-1004", "thread_id": "pub-1"},
                headers=headers_a,
            )
            assert denied.status_code == 403


def test_clm1001_semantic_rag_query_and_readonly_finalized_reports(client: TestClient, monkeypatch):
    """Verify enriched RAG query for CLM-1001 and read-only UI/API behavior on approved/rejected reports."""
    from src.agents.claim_specialist import run_claim_specialist
    from src.agents.policy_specialist import _build_retrieval_query

    claim_state = run_claim_specialist({
        "user_message": "Investigate claim CLM-1001 and check applicable policy wording.",
        "claim_id": "CLM-1001",
        "completed_agents": [],
        "findings": {},
        "errors": [],
    })
    enriched_query = _build_retrieval_query(claim_state)
    assert "comprehensive" in enriched_query.lower()
    assert "windscreen" in enriched_query.lower()
    assert "sedan" in enriched_query.lower()

    def _bridge_request(method, url, json=None, params=None, headers=None, timeout=None):
        path = "/" + url.split("://", 1)[1].split("/", 1)[1] if "://" in url else url
        return client.request(method=method, url=path, json=json, params=params, headers=headers)

    monkeypatch.setattr(requests, "request", _bridge_request)

    off_h = _auth_header(client, "officer1", "Officer@123")
    rev_h = _auth_header(client, "reviewer1", "Reviewer@123")

    # 1. Approved report: resubmission blocked (409) and Officer UI is read-only
    draft = client.post("/api/reports/draft", json={"claim_id": "CLM-1001", "use_rag": False}, headers=off_h).json()
    assert client.post("/api/reports/submit", json={**draft, "report_version": 1, "officer_notes": "Initial"}, headers=off_h).status_code == 200
    assert (
        client.post(
            f"/api/reports/{draft['report_id']}/decision",
            json={"report_version": 1, "claim_id": "CLM-1001", "decision": "approved", "comments": "Verified"},
            headers=rev_h,
        ).status_code
        == 200
    )
    assert (
        client.post("/api/reports/submit", json={**draft, "report_version": 1, "officer_notes": "Retry"}, headers=off_h).status_code
        == 409
    )

    at_off = AppTest.from_file(FRONTEND_APP, default_timeout=15).run()
    at_off.radio[0].set_value("Claim Officer Login").run()
    at_off.text_input[0].set_value("officer1")
    at_off.text_input[1].set_value("Officer@123")
    at_off.button[0].click().run()
    # CLM-1001 is selected first; verify read-only fields & approval clarification banner
    assert all(ta.disabled for ta in at_off.text_area)
    assert all(ti.disabled for ti in at_off.text_input)
    assert next(b for b in at_off.button if b.label == "Submit report for review").disabled
    assert not at_off.info  # No long blue banner in main summary
    assert any("Review Process: Completed" in cap.value for cap in at_off.caption)
    assert any(exp.label == "Assessment Details" for exp in at_off.expander)
    assert any("does not automatically confirm coverage" in cap.value for cap in at_off.caption)

    # 2. Rejected report: resubmission blocked (409)
    d5 = client.post("/api/reports/draft", json={"claim_id": "CLM-1005", "use_rag": False}, headers=off_h).json()
    assert client.post("/api/reports/submit", json={**d5, "report_version": 1, "officer_notes": "Expired"}, headers=off_h).status_code == 200
    assert (
        client.post(
            f"/api/reports/{d5['report_id']}/decision",
            json={"report_version": 1, "claim_id": "CLM-1005", "decision": "rejected", "comments": "Expired policy"},
            headers=rev_h,
        ).status_code
        == 200
    )
    assert client.post("/api/reports/submit", json={**d5, "report_version": 1, "officer_notes": "Retry"}, headers=off_h).status_code == 409

    # 3. Changes requested report remains editable in Officer UI
    d4 = client.post("/api/reports/draft", json={"claim_id": "CLM-1004", "use_rag": False}, headers=off_h).json()
    assert client.post("/api/reports/submit", json={**d4, "report_version": 1, "officer_notes": "Initial"}, headers=off_h).status_code == 200
    assert (
        client.post(
            f"/api/reports/{d4['report_id']}/decision",
            json={"report_version": 1, "claim_id": "CLM-1004", "decision": "request_changes", "comments": "Need police note"},
            headers=rev_h,
        ).status_code
        == 200
    )
    at_off.selectbox[0].set_value("CLM-1004").run()
    assert not any(ta.disabled for ta in at_off.text_area)
    assert not next(b for b in at_off.button if b.label == "Submit report for review").disabled


def test_reviewer_confirmed_coverage_decision_and_audit(client: TestClient, monkeypatch):
    """Verify Reviewer Confirmed Coverage decisions preserve deterministic coverage_status and log audit."""
    def _bridge_request(method, url, json=None, params=None, headers=None, timeout=None):
        path = "/" + url.split("://", 1)[1].split("/", 1)[1] if "://" in url else url
        return client.request(method=method, url=path, json=json, params=params, headers=headers)

    monkeypatch.setattr(requests, "request", _bridge_request)

    off_h = _auth_header(client, "officer1", "Officer@123")
    rev_h = _auth_header(client, "reviewer1", "Reviewer@123")

    # 1. Report with supporting evidence (CLM-1004) can be approved with Confirmed Coverage = covered
    d4 = client.post("/api/reports/draft", json={"claim_id": "CLM-1004", "use_rag": False}, headers=off_h).json()
    orig_cov = d4["coverage_status"]
    assert client.post("/api/reports/submit", json={**d4, "report_version": 1, "officer_notes": "Checked"}, headers=off_h).status_code == 200

    at_rev = AppTest.from_file(FRONTEND_APP, default_timeout=15).run()
    at_rev.radio[0].set_value("Reviewer Login").run()
    at_rev.text_input[0].set_value("reviewer1")
    at_rev.text_input[1].set_value("Reviewer@123")
    at_rev.button[0].click().run()

    cov_box = next(sb for sb in at_rev.selectbox if sb.label == "Confirmed Coverage Decision")
    cov_box.set_value("Covered")
    rev_comment = next(t for t in at_rev.text_area if t.label == "Mandatory reviewer comments")
    rev_comment.set_value("Confirmed coverage based on evidence.")
    next(b for b in at_rev.button if b.label == "Approve").click().run()
    assert any("Recorded 'approved'" in s.value for s in at_rev.success)

    saved = client.get(f"/api/reports/{d4['report_id']}", headers=rev_h).json()
    assert saved["report_status"] == "approved"
    assert saved["confirmed_coverage_status"] == "covered"
    assert saved["coverage_status"] == orig_cov  # deterministic preliminary assessment preserved

    audit = client.get(f"/api/audit?report_id={d4['report_id']}", headers=rev_h).json()["audit"]
    assert any("[Confirmed Coverage: covered]" in entry["comments"] for entry in audit)

    # 2. Report without evidence/citations cannot confirm 'covered' (400)
    d_unknown = client.post("/api/reports/draft", json={"claim_id": "CLM-9999", "use_rag": False}, headers=off_h).json()
    assert client.post("/api/reports/submit", json={**d_unknown, "report_version": 1, "officer_notes": "Missing"}, headers=off_h).status_code == 200
    no_ev = client.post(
        f"/api/reports/{d_unknown['report_id']}/decision",
        json={
            "report_version": 1,
            "claim_id": "CLM-9999",
            "decision": "approved",
            "confirmed_coverage_status": "covered",
            "comments": "Trying without evidence",
        },
        headers=rev_h,
    )
    assert no_ev.status_code == 400
