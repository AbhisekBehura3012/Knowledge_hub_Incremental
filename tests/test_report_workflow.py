"""Tests for three-role Report Agent, SQLite audit persistence, and interrupt/resume workflow."""

from pathlib import Path
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from src.agents.claim_specialist import run_claim_specialist
from src.agents.coordinator import generate_claim_report
from src.agents.schemas import ClaimReport, PolicyAnalysis, ReviewerDecision
from src.memory.report_store import (
    get_report,
    list_audit_trail,
    list_reports,
    record_reviewer_decision,
    save_report,
)
from src.workflows.report_graph import build_report_workflow


def test_report_generation_and_citations():
    claim_state = run_claim_specialist({"claim_id": "CLM-1004", "completed_agents": [], "findings": {}, "errors": []})
    claim_state["policy_analysis"] = PolicyAnalysis(
        answer="Accidental own-damage subject to inspection.",
        citations=["POL-001", "POL-003"],
    )
    out = generate_claim_report(claim_state)
    rpt: ClaimReport = out["claim_report"]
    assert rpt.report_id == "RPT-CLM-1004"
    assert rpt.report_version == 1
    assert rpt.report_status == "draft"
    assert rpt.estimated_repair_inr == 29500.0
    assert rpt.policy_citations == ["POL-001", "POL-003"]
    assert "police_report_if_required" in rpt.evidence_missing
    assert "Request missing evidence" in rpt.officer_recommendation


def test_sqlite_report_persistence_and_duplicate_blocking(tmp_path: Path):
    db_path = tmp_path / "claims.db"
    rpt = ClaimReport(
        report_id="RPT-CLM-1004",
        report_version=1,
        claim_id="CLM-1004",
        policy_number="POLICY-5004",
        incident_summary="Draft summary",
        coverage_status="needs_review",
        estimated_repair_inr=29500.0,
        policy_citations=["POL-001"],
        officer_recommendation="Inspect photos.",
        officer_notes="Photos checked.",
        report_status="submitted_for_review",
    )
    save_report(rpt, actor="officer_1", action="submitted_for_review", db_path=db_path)
    assert get_report("RPT-CLM-1004", db_path=db_path)["report_status"] == "submitted_for_review"
    assert len(list_reports(db_path=db_path)) == 1

    # Unauthorized approval blocked
    dec = ReviewerDecision(
        report_id="RPT-CLM-1004",
        report_version=1,
        claim_id="CLM-1004",
        decision="approved",
        comments="Looks good.",
    )
    unauth = record_reviewer_decision("RPT-CLM-1004", dec, authenticated_role="claim_officer", db_path=db_path)
    assert unauth["status"] == "error" and unauth["error"] == "UNAUTHORIZED_ACTION"

    # Authorized reviewer approval succeeds
    ok = record_reviewer_decision("RPT-CLM-1004", dec, authenticated_role="reviewer", db_path=db_path)
    assert ok["status"] == "ok" and ok["report"]["report_status"] == "approved"

    # Duplicate approval blocked for same (report_id, report_version, status)
    dup = record_reviewer_decision("RPT-CLM-1004", dec, authenticated_role="reviewer", db_path=db_path)
    assert dup["status"] == "error" and dup["error"] == "DUPLICATE_DECISION"
    assert len(list_audit_trail("RPT-CLM-1004", db_path=db_path)) == 2


def test_reviewer_rejection(tmp_path: Path):
    db_path = tmp_path / "claims_rej.db"
    rpt = ClaimReport(
        report_id="RPT-CLM-1005",
        report_version=1,
        claim_id="CLM-1005",
        incident_summary="Expired policy.",
        coverage_status="not_covered",
        report_status="submitted_for_review",
    )
    save_report(rpt, db_path=db_path)
    dec = ReviewerDecision(
        report_id="RPT-CLM-1005",
        report_version=1,
        claim_id="CLM-1005",
        decision="rejected",
        comments="Policy expired before incident.",
    )
    res = record_reviewer_decision("RPT-CLM-1005", dec, authenticated_role="reviewer", db_path=db_path)
    assert res["status"] == "ok" and res["report"]["report_status"] == "rejected"


def test_complete_workflow_request_changes_and_approval(tmp_path: Path, mock_llm):
    db_path = tmp_path / "wf_claims.db"
    graph = build_report_workflow(checkpointer=InMemorySaver(), llm=mock_llm, db_path=db_path)
    cfg = {"configurable": {"thread_id": "three-role-1"}}

    # 1. Run until Claim Officer interrupt
    p1 = graph.invoke({"user_message": "Assess CLM-1004", "user_role": "customer"}, config=cfg)
    assert "__interrupt__" in p1
    assert p1["__interrupt__"][0].value["stage"] == "officer_review"
    assert p1["__interrupt__"][0].value["report_version"] == 1

    # 2. Officer edits & submits v1 -> pauses at Reviewer interrupt
    p2 = graph.invoke(
        Command(
            resume={
                "authenticated_role": "claim_officer",
                "incident_summary": "Edited officer summary for CLM-1004.",
                "officer_notes": "Initial photos verified.",
            }
        ),
        config=cfg,
    )
    assert "__interrupt__" in p2
    assert p2["__interrupt__"][0].value["stage"] == "reviewer_review"

    # 3. Reviewer requests changes -> loops back to Claim Officer interrupt
    p3 = graph.invoke(
        Command(
            resume={
                "authenticated_role": "reviewer",
                "decision": "request_changes",
                "comments": "Please attach police report note.",
            }
        ),
        config=cfg,
    )
    assert "__interrupt__" in p3
    assert p3["__interrupt__"][0].value["stage"] == "officer_review"

    # 4. Officer resubmits -> increments to v2 and pauses at Reviewer interrupt
    p4 = graph.invoke(
        Command(
            resume={
                "authenticated_role": "claim_officer",
                "officer_notes": "Added police report note.",
            }
        ),
        config=cfg,
    )
    assert "__interrupt__" in p4
    assert p4["__interrupt__"][0].value["stage"] == "reviewer_review"
    assert p4["__interrupt__"][0].value["report_version"] == 2

    # 5. Reviewer approves v2 -> finalize_review -> response_agent -> END
    final = graph.invoke(
        Command(
            resume={
                "authenticated_role": "reviewer",
                "decision": "approved",
                "comments": "All evidence complete; approved.",
            }
        ),
        config=cfg,
    )
    assert final["report_status"] == "approved"
    assert final["claim_report"].report_version == 2
    assert final["claim_report"].report_status == "approved"
    assert final["final_answer"].subject == "KnowledgeHub Summary"
    assert len(list_audit_trail("RPT-CLM-1004", db_path=db_path)) == 4
