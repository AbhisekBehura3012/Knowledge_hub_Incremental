"""SQLite persistence and audit trail for ClaimReport and ReviewerDecision."""

import json
from contextlib import closing
from datetime import datetime, timezone

from src.agents.schemas import ClaimReport
from src.database import get_connection
from src.tools.guardrails import check_claim_action_permission


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def _upsert_report_and_audit(conn, report, actor, action, comments, now):
    conn.execute(
        """INSERT OR REPLACE INTO claim_reports
        (report_id, report_version, claim_id, report_status, is_demo, payload_json, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (report.report_id, report.report_version, report.claim_id, report.report_status, int(report.is_demo), report.model_dump_json(), now),
    )
    conn.execute(
        """INSERT INTO report_audit
        (report_id, report_version, claim_id, actor, action, comments, is_demo, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (report.report_id, report.report_version, report.claim_id, actor, action, comments, int(report.is_demo), now),
    )


def save_report(report, actor="claim_officer_demo", action="saved_report", comments="", db_path=None):
    now = _now_iso()
    with closing(get_connection(db_path)) as conn, conn:
        _upsert_report_and_audit(conn, report, actor, action, comments or report.officer_notes, now)
    return {"status": "ok", "report_id": report.report_id, "report_version": report.report_version, "report_status": report.report_status}


def get_report(report_id, report_version=None, db_path=None):
    with closing(get_connection(db_path)) as conn:
        if report_version is not None:
            row = conn.execute("SELECT payload_json FROM claim_reports WHERE report_id = ? AND report_version = ?", (report_id, report_version)).fetchone()
        else:
            row = conn.execute("SELECT payload_json FROM claim_reports WHERE report_id = ? ORDER BY report_version DESC LIMIT 1", (report_id,)).fetchone()
    return json.loads(row["payload_json"]) if row else None


def list_reports(status=None, db_path=None):
    with closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            """SELECT cr.payload_json FROM claim_reports cr
            INNER JOIN (SELECT report_id, MAX(report_version) AS max_ver FROM claim_reports GROUP BY report_id) latest
            ON cr.report_id = latest.report_id AND cr.report_version = latest.max_ver
            ORDER BY cr.updated_at DESC"""
        ).fetchall()
    reports = [json.loads(r["payload_json"]) for r in rows]
    return [r for r in reports if r.get("report_status") == status] if status else reports


def list_audit_trail(report_id=None, db_path=None):
    with closing(get_connection(db_path)) as conn:
        if report_id:
            rows = conn.execute("SELECT * FROM report_audit WHERE report_id = ? ORDER BY id DESC", (report_id,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM report_audit ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def record_reviewer_decision(report_id, decision, authenticated_role, db_path=None):
    """Authorize reviewer, block duplicate decisions on (id, version, status), and persist audit trail."""
    action_map = {"approved": "approve_report", "rejected": "reject_report", "request_changes": "request_changes"}
    perm = check_claim_action_permission(authenticated_role or "customer", action_map[decision.decision], authenticated_role)
    if not perm.get("allowed"):
        return {"status": "error", "error": "UNAUTHORIZED_ACTION", "message": perm.get("message", "Unauthorized.")}

    existing = get_report(report_id, report_version=decision.report_version, db_path=db_path)
    if not existing:
        return {"status": "error", "error": "REPORT_NOT_FOUND", "message": f"Report '{report_id}' v{decision.report_version} not found."}
    if existing.get("report_status") in {"approved", "rejected"}:
        return {"status": "error", "error": "DUPLICATE_DECISION", "message": f"Report '{report_id}' v{decision.report_version} is already {existing['report_status']}; duplicate decisions are blocked."}

    status_map = {"approved": "approved", "rejected": "rejected", "request_changes": "changes_requested"}
    now = _now_iso()
    report = ClaimReport(**existing)
    report.report_status = status_map[decision.decision]
    if decision.confirmed_coverage_status is not None:
        report.confirmed_coverage_status = decision.confirmed_coverage_status

    audit_comments = decision.comments
    if decision.confirmed_coverage_status:
        audit_comments = f"{decision.comments} [Confirmed Coverage: {decision.confirmed_coverage_status}]"

    with closing(get_connection(db_path)) as conn, conn:
        _upsert_report_and_audit(conn, report, decision.reviewer_id, decision.decision, audit_comments, now)
        conn.execute(
            """INSERT INTO reviewer_decisions
            (report_id, report_version, claim_id, decision, comments, reviewer_id, is_demo, decided_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (report.report_id, report.report_version, report.claim_id, decision.decision, decision.comments, decision.reviewer_id, int(decision.is_demo), now),
        )
    return {"status": "ok", "report": report.model_dump(), "decision": decision.model_dump()}


def save_report_workflow(report_id, report_version, thread_id, workflow_status, claim_id, db_path=None):
    """Persist mapping between report_id, report_version, LangGraph thread_id, and workflow_status."""
    now = _now_iso()
    with closing(get_connection(db_path)) as conn, conn:
        conn.execute(
            """INSERT INTO report_workflows
            (report_id, report_version, thread_id, workflow_status, claim_id, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(report_id) DO UPDATE SET
                report_version = excluded.report_version,
                thread_id = excluded.thread_id,
                workflow_status = excluded.workflow_status,
                claim_id = excluded.claim_id,
                updated_at = excluded.updated_at""",
            (report_id, int(report_version), thread_id, workflow_status, claim_id, now),
        )


def get_report_workflow(report_id, db_path=None):
    """Fetch persisted workflow mapping for a report_id."""
    with closing(get_connection(db_path)) as conn:
        row = conn.execute(
            "SELECT report_id, report_version, thread_id, workflow_status, claim_id, updated_at FROM report_workflows WHERE report_id = ?",
            (report_id,),
        ).fetchone()
    return dict(row) if row else None


def list_report_workflows(db_path=None):
    """List all persisted report workflow mappings keyed by report_id."""
    with closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            "SELECT report_id, report_version, thread_id, workflow_status, claim_id, updated_at FROM report_workflows ORDER BY updated_at DESC"
        ).fetchall()
    return {r["report_id"]: dict(r) for r in rows}
