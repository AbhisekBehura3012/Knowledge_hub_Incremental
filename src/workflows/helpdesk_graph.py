"""LangGraph 4-agent Supervisor-Worker workflow with HITL interrupt."""

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.agents.claim_specialist import run_claim_specialist
from src.agents.coordinator import generate_final_response
from src.agents.policy_specialist import run_policy_specialist
from src.agents.schemas import OfficerDecision
from src.agents.supervisor import run_supervisor
from src.tools.guardrails import check_claim_action_permission
from src.workflows.state import HelpdeskState


def human_review_node(state):
    """Pause workflow via LangGraph interrupt() for human Claim Officer review."""
    completed = list(state.get("completed_agents", []))
    findings = dict(state.get("findings", {}))
    errors = list(state.get("errors", []))
    assessment = state.get("claim_assessment")
    claim_id = state.get("claim_id") or (assessment.claim_id if assessment else "UNKNOWN")

    resume_data = interrupt({
        "claim_id": claim_id,
        "coverage_status": assessment.coverage_status if assessment else "unknown",
        "estimated_repair_inr": assessment.estimated_repair_inr if assessment else 0.0,
        "evidence_missing": assessment.evidence_missing if assessment else [],
        "summary": assessment.summary if assessment else "Human Claim Officer review requested.",
    })

    if not isinstance(resume_data, dict):
        return {"completed_agents": completed + ["human"], "errors": errors + ["Invalid human review resume payload."]}

    auth = check_claim_action_permission(state.get("user_role", "customer"), "human_review", resume_data.get("authenticated_role"))
    if not auth.get("allowed"):
        return {"completed_agents": completed + ["human"], "errors": errors + [auth.get("message", "Unauthorized review attempt.")]}

    try:
        decision = OfficerDecision(
            claim_id=resume_data.get("claim_id", claim_id),
            decision=resume_data.get("decision"),
            reviewer_notes=resume_data.get("reviewer_notes", ""),
            evidence_reviewed=resume_data.get("evidence_reviewed", []),
        )
    except Exception as exc:
        return {"completed_agents": completed + ["human"], "errors": errors + [f"Invalid OfficerDecision: {exc}"]}

    findings["human_review"] = decision.model_dump()
    return {"officer_decision": decision, "findings": findings, "completed_agents": completed + ["human"], "errors": errors}


def route_from_supervisor(state):
    return {"claim": "claim_specialist", "account": "claim_specialist", "policy": "policy_specialist", "human": "human_review", "finish": "coordinator"}.get(
        state.get("next_agent", "finish"), "coordinator"
    )


def build_graph(checkpointer=None, store=None, llm=None):
    builder = StateGraph(HelpdeskState)
    builder.add_node("supervisor", lambda s: run_supervisor(s, llm=llm))
    builder.add_node("claim_specialist", lambda s: run_claim_specialist(s, llm=llm))
    builder.add_node("policy_specialist", lambda s: run_policy_specialist(s, llm=llm))
    builder.add_node("human_review", human_review_node)
    builder.add_node("coordinator", lambda s: generate_final_response(s, llm=llm))

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", route_from_supervisor, {
        "claim_specialist": "claim_specialist",
        "policy_specialist": "policy_specialist",
        "human_review": "human_review",
        "coordinator": "coordinator",
    })
    for node in ("claim_specialist", "policy_specialist", "human_review"):
        builder.add_edge(node, "supervisor")
    builder.add_edge("coordinator", END)

    return builder.compile(checkpointer=checkpointer, store=store)
