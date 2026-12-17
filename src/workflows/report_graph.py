"""Three-role LangGraph workflow: Customer -> Supervisor/Specialists -> Report -> Officer -> Reviewer."""

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.agents.claim_specialist import run_claim_specialist
from src.agents.coordinator import generate_claim_report, generate_final_response
from src.agents.policy_specialist import run_policy_specialist
from src.agents.schemas import ClaimReport, ReviewerDecision
from src.agents.supervisor import run_supervisor
from src.memory.report_store import list_audit_trail, record_reviewer_decision, save_report
from src.tools.guardrails import check_claim_action_permission
from src.workflows.helpdesk_graph import route_from_supervisor
from src.workflows.state import HelpdeskState

MAX_REVIEW_CYCLES = 3


def _route_after_supervisor(state):
    next_agent = state.get("next_agent", "finish")
    return "generate_report" if next_agent in {"finish", "human"} else route_from_supervisor(state)


def officer_review_node(state, db_path=None):
    report = state.get("claim_report")
    errors = list(state.get("errors", []))
    if not report:
        return {"errors": errors + ["No ClaimReport available for officer review."]}

    resume_data = interrupt({
        "stage": "officer_review", "report_id": report.report_id, "report_version": report.report_version,
        "claim_id": report.claim_id, "report_status": report.report_status,
        "incident_summary": report.incident_summary, "officer_recommendation": report.officer_recommendation,
        "officer_notes": report.officer_notes,
    })
    if not isinstance(resume_data, dict):
        return {"errors": errors + ["Invalid officer review payload."]}

    auth = check_claim_action_permission(resume_data.get("authenticated_role") or "customer", "submit_report", resume_data.get("authenticated_role"))
    if not auth.get("allowed"):
        return {"errors": errors + [auth.get("message", "Unauthorized report submission.")]}

    next_ver = report.report_version + 1 if report.report_status == "changes_requested" else report.report_version
    updated = report.model_copy(update={
        "report_version": next_ver,
        "incident_summary": resume_data.get("incident_summary", report.incident_summary),
        "officer_recommendation": resume_data.get("officer_recommendation", report.officer_recommendation),
        "officer_notes": resume_data.get("officer_notes", report.officer_notes),
        "report_status": "submitted_for_review",
        "is_demo": bool(resume_data.get("is_demo", False)),
    })
    save_report(updated, actor=resume_data.get("officer_id", "claim_officer_demo"), action="submitted_for_review", comments=updated.officer_notes, db_path=db_path)

    findings = {**state.get("findings", {}), "report": updated.model_dump()}
    return {"claim_report": updated, "report_status": updated.report_status, "findings": findings, "audit_trail": list_audit_trail(updated.report_id, db_path=db_path), "errors": errors}


def reviewer_review_node(state, db_path=None):
    report = state.get("claim_report")
    errors = list(state.get("errors", []))
    if not report:
        return {"errors": errors + ["No ClaimReport available for reviewer."]}

    resume_data = interrupt({
        "stage": "reviewer_review", "report_id": report.report_id, "report_version": report.report_version,
        "claim_id": report.claim_id, "report_status": report.report_status, "policy_citations": report.policy_citations,
        "officer_recommendation": report.officer_recommendation, "officer_notes": report.officer_notes,
    })
    if not isinstance(resume_data, dict):
        return {"errors": errors + ["Invalid reviewer payload."]}

    try:
        decision = ReviewerDecision(
            report_id=report.report_id, report_version=report.report_version, claim_id=report.claim_id,
            decision=resume_data.get("decision"),
            confirmed_coverage_status=resume_data.get("confirmed_coverage_status"),
            comments=resume_data.get("comments", ""),
            reviewer_id=resume_data.get("reviewer_id", "reviewer_demo"), is_demo=bool(resume_data.get("is_demo", False)),
        )
    except Exception as exc:
        return {"errors": errors + [f"Invalid ReviewerDecision: {exc}"]}

    rec = record_reviewer_decision(report.report_id, decision, resume_data.get("authenticated_role"), db_path=db_path)
    if rec.get("status") != "ok":
        return {"errors": errors + [rec.get("message", "Reviewer decision failed.")]}

    updated = ClaimReport(**rec["report"])
    findings = {**state.get("findings", {}), "report": updated.model_dump(), "reviewer_decision": decision.model_dump()}
    return {"claim_report": updated, "reviewer_decision": decision, "report_status": updated.report_status, "findings": findings, "audit_trail": list_audit_trail(updated.report_id, db_path=db_path), "errors": errors}


def finalize_review_node(state):
    report = state.get("claim_report")
    findings = dict(state.get("findings", {}))
    if report:
        findings["final_review_status"] = f"{report.report_id} v{report.report_version}: {report.report_status}"
    return {"findings": findings}


def _route_after_officer(state):
    return "reviewer_review" if state.get("report_status") == "submitted_for_review" else "officer_review"


def route_after_reviewer(state):
    report = state.get("claim_report")
    status = state.get("report_status")
    if status == "changes_requested" and (report.report_version if report else 1) < MAX_REVIEW_CYCLES:
        return "officer_review"
    if status in {"approved", "rejected", "changes_requested"}:
        return "finalize_review"
    return "reviewer_review"


def build_report_workflow(checkpointer=None, store=None, llm=None, db_path=None):
    builder = StateGraph(HelpdeskState)
    builder.add_node("supervisor", lambda s: run_supervisor(s, llm=llm))
    builder.add_node("claim_specialist", lambda s: run_claim_specialist(s, llm=llm))
    builder.add_node("policy_specialist", lambda s: run_policy_specialist(s, llm=llm))
    builder.add_node("generate_report", lambda s: generate_claim_report(s, llm=llm))
    builder.add_node("officer_review", lambda s: officer_review_node(s, db_path=db_path))
    builder.add_node("reviewer_review", lambda s: reviewer_review_node(s, db_path=db_path))
    builder.add_node("finalize_review", finalize_review_node)
    builder.add_node("coordinator", lambda s: generate_final_response(s, llm=llm))

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", _route_after_supervisor, {
        "claim_specialist": "claim_specialist",
        "policy_specialist": "policy_specialist",
        "generate_report": "generate_report",
    })
    builder.add_edge("claim_specialist", "supervisor")
    builder.add_edge("policy_specialist", "supervisor")
    builder.add_edge("generate_report", "officer_review")
    builder.add_conditional_edges("officer_review", _route_after_officer, {"reviewer_review": "reviewer_review", "officer_review": "officer_review"})
    builder.add_conditional_edges("reviewer_review", route_after_reviewer, {"officer_review": "officer_review", "finalize_review": "finalize_review", "reviewer_review": "reviewer_review"})
    builder.add_edge("finalize_review", "coordinator")
    builder.add_edge("coordinator", END)

    return builder.compile(checkpointer=checkpointer, store=store)
