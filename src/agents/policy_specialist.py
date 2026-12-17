"""Policy Specialist: role-filtered retrieval and grounded policy analysis."""

from src.rag.answer_generator import generate_policy_answer
from src.retrieval import retrieve_documents


def _build_retrieval_query(state):
    """Build a semantic policy/SOP retrieval query using claim and policy context when available."""
    user_message = (state.get("user_message") or "").strip()
    claim = state.get("claim_record") or {}
    policy = state.get("policy_record") or {}
    assessment = state.get("claim_assessment")

    parts = []
    policy_type = policy.get("policy_type")
    damage_type = claim.get("damage_type")
    vehicle_type = claim.get("vehicle_type")
    desc = claim.get("reported_description")

    if policy_type or damage_type:
        pt = str(policy_type or "motor").replace("_", " ")
        dt = str(damage_type or "damage").replace("_", " ")
        vt = str(vehicle_type or "vehicle").replace("_", " ")
        parts.append(
            f"{pt} motor insurance policy coverage rules exclusions deductibles and evidence requirements for {dt} on {vt}"
        )
    if desc:
        parts.append(str(desc))
    if assessment and getattr(assessment, "evidence_missing", None):
        missing = ", ".join(str(x).replace("_", " ") for x in assessment.evidence_missing)
        parts.append(f"required evidence {missing}")
    if user_message and not parts:
        parts.append(user_message)
    elif user_message and policy_type is None and damage_type is None:
        parts.append(user_message)

    return ". ".join(p for p in parts if p)


def run_policy_specialist(state, llm=None):
    """Retrieve policy/SOP documents via ChromaDB and synthesize grounded analysis."""
    completed = list(state.get("completed_agents", []))
    findings = dict(state.get("findings", {}))
    errors = list(state.get("errors", []))

    query = _build_retrieval_query(state)
    rag_resp = retrieve_documents(query=query, k=4, user_role=state.get("user_role", "customer"))
    if rag_resp.get("status") != "ok":
        errors.append(rag_resp.get("message", "RAG retrieval failed."))

    hits = rag_resp.get("results", [])
    citations = rag_resp.get("citations", [])
    analysis, err = generate_policy_answer(query, hits, citations, policy_number=state.get("policy_number"), llm=llm)
    if err:
        errors.append(err)

    findings["policy"] = analysis.model_dump()
    if "policy" not in completed:
        completed.append("policy")
    return {"retrieved_documents": hits, "policy_analysis": analysis, "findings": findings, "completed_agents": completed, "errors": errors}
