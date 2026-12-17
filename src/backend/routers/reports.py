"""Claim report workflow endpoints backed by LangGraph report_graph and SQLite."""

from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, status
from langgraph.types import Command

from src.backend.deps import get_backend_state, require_roles
from src.backend.schemas import (
    GenerateDraftRequest,
    ReviewerDecisionRequest,
    SubmitReportRequest,
    UserInfo,
)
from src.memory import (
    get_report,
    get_report_workflow,
    list_audit_trail,
    list_report_workflows,
    list_reports,
    save_report_workflow,
)
from src.tools.guardrails import validate_claim_id
from src.workflows.report_graph import MAX_REVIEW_CYCLES

router = APIRouter(prefix="/api", tags=["reports"])


def _inspect_workflow(report_graph, thread_id: str) -> dict:
    """Inspect a LangGraph report_graph checkpoint for stage and ClaimReport."""
    snapshot = report_graph.get_state({"configurable": {"thread_id": thread_id}})
    if not snapshot or not snapshot.values:
        return {"has_checkpoint": False, "stage": None, "report": None, "state": {}}

    values = snapshot.values
    report_obj = values.get("claim_report")
    report_dict = report_obj.model_dump() if hasattr(report_obj, "model_dump") else report_obj

    stage = None
    next_nodes = tuple(getattr(snapshot, "next", ()) or ())
    if "officer_review" in next_nodes:
        stage = "officer_review"
    elif "reviewer_review" in next_nodes:
        stage = "reviewer_review"
    elif not next_nodes:
        stage = "completed"
    else:
        stage = str(next_nodes[0])

    return {
        "has_checkpoint": True,
        "stage": stage,
        "report": report_dict,
        "state": values,
    }


@router.post("/reports/draft")
def create_draft_report(
    payload: GenerateDraftRequest,
    current_user: UserInfo = Depends(require_roles("claim_officer", "reviewer")),
    backend: dict = Depends(get_backend_state),
):
    check = validate_claim_id(payload.claim_id)
    if not check["valid"]:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=check["message"])

    claim_id = check["claim_id"]
    report_id = f"RPT-{claim_id}"
    report_graph = backend["report_graph"]
    db_path = backend["db_path"]

    # Reuse existing active workflow if one is already paused/in-progress.
    existing_wf = get_report_workflow(report_id, db_path=db_path)
    if existing_wf:
        info = _inspect_workflow(report_graph, existing_wf["thread_id"])
        if info["has_checkpoint"] and info["report"]:
            if existing_wf["workflow_status"] not in {"approved", "rejected", "completed"}:
                return {
                    **info["report"],
                    "thread_id": existing_wf["thread_id"],
                    "workflow_status": info["stage"] or existing_wf["workflow_status"],
                    "has_checkpoint": True,
                }
            return {
                **info["report"],
                "thread_id": existing_wf["thread_id"],
                "workflow_status": existing_wf["workflow_status"],
                "has_checkpoint": True,
            }

    thread_id = f"rpt-{claim_id}-{uuid4().hex[:8]}"
    report_graph.invoke(
        {
            "user_message": f"Investigate claim {claim_id} and check applicable policy wording.",
            "claim_id": claim_id,
            "user_role": "claim_officer",
            "completed_agents": [],
            "supervisor_steps": 0,
            "findings": {},
            "errors": [],
        },
        config={"configurable": {"thread_id": thread_id}},
    )

    info = _inspect_workflow(report_graph, thread_id)
    if not info["has_checkpoint"] or not info["report"]:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Report workflow did not produce a draft ClaimReport.",
        )

    report_dict = info["report"]
    stage = info["stage"] or "officer_review"
    save_report_workflow(
        report_id=report_dict["report_id"],
        report_version=report_dict.get("report_version", 1),
        thread_id=thread_id,
        workflow_status=stage,
        claim_id=claim_id,
        db_path=db_path,
    )
    return {
        **report_dict,
        "thread_id": thread_id,
        "workflow_status": stage,
        "has_checkpoint": True,
    }


@router.get("/reports/by-claim/{claim_id}")
def get_report_by_claim(
    claim_id: str,
    current_user: UserInfo = Depends(require_roles("claim_officer", "reviewer")),
    backend: dict = Depends(get_backend_state),
):
    check = validate_claim_id(claim_id)
    if not check["valid"]:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=check["message"])

    norm_claim_id = check["claim_id"]
    report_id = f"RPT-{norm_claim_id}"
    db_path = backend["db_path"]
    wf = get_report_workflow(report_id, db_path=db_path)
    if wf:
        info = _inspect_workflow(backend["report_graph"], wf["thread_id"])
        if info["has_checkpoint"] and info["report"]:
            return {
                **info["report"],
                "thread_id": wf["thread_id"],
                "workflow_status": info["stage"] or wf["workflow_status"],
                "has_checkpoint": True,
            }

    legacy = get_report(report_id, db_path=db_path)
    if legacy:
        return {
            **legacy,
            "thread_id": None,
            "workflow_status": legacy.get("report_status"),
            "has_checkpoint": False,
        }
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No report found for claim '{norm_claim_id}'.")


@router.post("/reports/submit")
def submit_report(
    payload: SubmitReportRequest,
    current_user: UserInfo = Depends(require_roles("claim_officer", "reviewer")),
    backend: dict = Depends(get_backend_state),
):
    db_path = backend["db_path"]
    report_graph = backend["report_graph"]
    wf = get_report_workflow(payload.report_id, db_path=db_path)
    if not wf:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"No active LangGraph workflow found for '{payload.report_id}'. Generate a draft first.",
        )

    info = _inspect_workflow(report_graph, wf["thread_id"])
    if not info["has_checkpoint"] or not info["report"]:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"LangGraph checkpoint is missing for '{payload.report_id}'.",
        )
    existing = info["report"]
    if existing.get("report_status") in {"approved", "rejected"} or info["stage"] == "completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Report '{payload.report_id}' is finalized ({existing.get('report_status')}) and cannot be resubmitted.",
        )
    if info["stage"] != "officer_review":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Report '{payload.report_id}' is at stage '{info['stage']}', not 'officer_review'.",
        )
    if existing.get("report_status") == "changes_requested":
        expected_ver = int(existing.get("report_version", 1)) + 1
        if expected_ver > MAX_REVIEW_CYCLES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Maximum review cycles ({MAX_REVIEW_CYCLES}) reached; report cannot be resubmitted.",
            )
        if payload.report_version != expected_ver:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Expected report_version {expected_ver} after changes_requested, got {payload.report_version}.",
            )

    report_graph.invoke(
        Command(
            resume={
                "authenticated_role": current_user.role,
                "officer_id": current_user.username,
                "incident_summary": payload.incident_summary,
                "officer_recommendation": payload.officer_recommendation,
                "officer_notes": payload.officer_notes,
                "is_demo": payload.is_demo,
            }
        ),
        config={"configurable": {"thread_id": wf["thread_id"]}},
    )

    updated_info = _inspect_workflow(report_graph, wf["thread_id"])
    updated = updated_info["report"] or existing
    next_stage = updated_info["stage"] or "reviewer_review"
    save_report_workflow(
        report_id=updated["report_id"],
        report_version=updated.get("report_version", 1),
        thread_id=wf["thread_id"],
        workflow_status=next_stage,
        claim_id=updated["claim_id"],
        db_path=db_path,
    )
    return {
        "status": "ok",
        "report_id": updated["report_id"],
        "report_version": updated["report_version"],
        "report_status": updated["report_status"],
        "thread_id": wf["thread_id"],
        "workflow_status": next_stage,
        "report": updated,
    }


@router.get("/reports")
def get_reports(
    status_filter: str | None = Query(default=None, alias="status"),
    current_user: UserInfo = Depends(require_roles("claim_officer", "reviewer")),
    backend: dict = Depends(get_backend_state),
):
    db_path = backend["db_path"]
    reports = list_reports(status=status_filter, db_path=db_path)
    workflows = list_report_workflows(db_path=db_path)
    enriched = []
    for rpt in reports:
        wf = workflows.get(rpt["report_id"])
        has_cp = False
        wf_status = rpt.get("report_status")
        thread_id = None
        if wf:
            thread_id = wf["thread_id"]
            info = _inspect_workflow(backend["report_graph"], thread_id)
            has_cp = info["has_checkpoint"]
            wf_status = info["stage"] or wf["workflow_status"]
        enriched.append({
            **rpt,
            "thread_id": thread_id,
            "workflow_status": wf_status,
            "has_checkpoint": has_cp,
        })
    return {"reports": enriched, "count": len(enriched)}


@router.get("/reports/{report_id}")
def get_single_report(
    report_id: str,
    version: int | None = Query(default=None, ge=1),
    current_user: UserInfo = Depends(require_roles("claim_officer", "reviewer")),
    backend: dict = Depends(get_backend_state),
):
    db_path = backend["db_path"]
    wf = get_report_workflow(report_id, db_path=db_path)
    report = get_report(report_id, report_version=version, db_path=db_path)

    if wf:
        info = _inspect_workflow(backend["report_graph"], wf["thread_id"])
        if report is None and version is None and info["has_checkpoint"] and info["report"]:
            report = info["report"]
        if report:
            return {
                **report,
                "thread_id": wf["thread_id"],
                "workflow_status": info["stage"] or wf["workflow_status"],
                "has_checkpoint": info["has_checkpoint"],
            }

    if not report:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Report '{report_id}' not found.")
    return {**report, "thread_id": None, "workflow_status": report.get("report_status"), "has_checkpoint": False}


@router.post("/reports/{report_id}/decision")
def decide_report(
    report_id: str,
    payload: ReviewerDecisionRequest,
    current_user: UserInfo = Depends(require_roles("reviewer")),
    backend: dict = Depends(get_backend_state),
):
    db_path = backend["db_path"]
    report_graph = backend["report_graph"]
    wf = get_report_workflow(report_id, db_path=db_path)
    if not wf:
        legacy = get_report(report_id, report_version=payload.report_version, db_path=db_path)
        if legacy:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Report '{report_id}' has no active LangGraph workflow checkpoint and cannot be resumed.",
            )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report '{report_id}' v{payload.report_version} not found.",
        )

    info = _inspect_workflow(report_graph, wf["thread_id"])
    if not info["has_checkpoint"] or not info["report"]:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"LangGraph checkpoint is missing for report '{report_id}'.",
        )

    existing = info["report"]
    if existing.get("report_status") in {"approved", "rejected"} or info["stage"] == "completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Report '{report_id}' v{existing.get('report_version')} is already {existing.get('report_status')}; duplicate decisions are blocked.",
        )
    if info["stage"] != "reviewer_review":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Report '{report_id}' is at stage '{info['stage']}', not 'reviewer_review'.",
        )
    if existing.get("claim_id") != payload.claim_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Claim ID '{payload.claim_id}' does not match report claim '{existing.get('claim_id')}'.",
        )
    if int(existing.get("report_version", 1)) != payload.report_version:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Version mismatch: active report is v{existing.get('report_version')}, got v{payload.report_version}.",
        )
    if payload.decision == "request_changes" and payload.report_version >= MAX_REVIEW_CYCLES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Maximum review cycles ({MAX_REVIEW_CYCLES}) reached; report must be approved or rejected.",
        )
    if payload.confirmed_coverage_status in {"covered", "not_covered"}:
        has_evidence = bool(existing.get("evidence_present") or existing.get("policy_citations"))
        if not has_evidence:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Supporting evidence or policy citations are required before confirming coverage.",
            )

    report_graph.invoke(
        Command(
            resume={
                "authenticated_role": current_user.role,
                "reviewer_id": current_user.username,
                "decision": payload.decision,
                "confirmed_coverage_status": payload.confirmed_coverage_status,
                "comments": payload.comments.strip(),
                "is_demo": payload.is_demo,
            }
        ),
        config={"configurable": {"thread_id": wf["thread_id"]}},
    )

    updated_info = _inspect_workflow(report_graph, wf["thread_id"])
    updated = updated_info["report"] or existing
    next_stage = updated_info["stage"] or updated.get("report_status", "completed")
    if updated.get("report_status") in {"approved", "rejected"}:
        next_stage = updated["report_status"]

    save_report_workflow(
        report_id=updated["report_id"],
        report_version=updated.get("report_version", 1),
        thread_id=wf["thread_id"],
        workflow_status=next_stage,
        claim_id=updated["claim_id"],
        db_path=db_path,
    )

    decision_obj = updated_info["state"].get("reviewer_decision")
    return {
        "status": "ok",
        "report": updated,
        "decision": decision_obj.model_dump() if hasattr(decision_obj, "model_dump") else decision_obj,
        "thread_id": wf["thread_id"],
        "workflow_status": next_stage,
    }


@router.get("/audit")
def get_audit_trail(
    report_id: str | None = Query(default=None),
    current_user: UserInfo = Depends(require_roles("claim_officer", "reviewer")),
    backend: dict = Depends(get_backend_state),
):
    entries = list_audit_trail(report_id=report_id, db_path=backend["db_path"])
    return {"audit": entries, "count": len(entries)}
