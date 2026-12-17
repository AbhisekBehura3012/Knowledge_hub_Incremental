"""Supervisor Agent: intent understanding, identifier extraction, and dynamic routing."""

import re

from src.agents.gemini import get_gemini_llm
from src.agents.schemas import IntentClassification, SupervisorDecision
from src.config import settings


def format_recent_messages(messages, limit=4):
    if not messages:
        return "None"
    return "\n".join(f"{getattr(m, 'type', 'message')}: {getattr(m, 'content', str(m))}" for m in messages[-limit:])


def _fallback_intent(user_message):
    claim_match = re.search(r"\bCLM-\d{4}\b", user_message.upper())
    policy_match = re.search(r"\bPOLICY-\d{4}\b", user_message.upper())
    claim_id = claim_match.group(0) if claim_match else None
    policy_number = policy_match.group(0) if policy_match else None

    if claim_id:
        intent = "claim_assessment"
    elif policy_number:
        intent = "account_inquiry"
    elif any(w in user_message.lower() for w in ("policy", "cover", "deductible", "sop", "theft", "fire")):
        intent = "policy_question"
    else:
        intent = "general_help"

    return IntentClassification(intent=intent, claim_id=claim_id, policy_number=policy_number, summary=user_message[:200])


def classify_intent(state, llm=None):
    user_message = state.get("user_message", "")
    history_text = format_recent_messages(state.get("messages", []))
    errors = list(state.get("errors", []))

    prompt = (
        "You are the Supervisor Agent for KnowledgeHub, a motor insurance claims assistant.\n"
        "Classify the user's request into one of: claim_status, claim_assessment, "
        "policy_question, account_inquiry, general_help.\n"
        "Extract claim_id (CLM-XXXX) and policy_number (POLICY-XXXX) if present.\n\n"
        f"Recent conversation:\n{history_text}\n\n"
        f"Current user message:\n{user_message}"
    )

    try:
        model = llm or get_gemini_llm()
        result = model.with_structured_output(IntentClassification).invoke(prompt)
    except Exception as exc:
        errors.append(f"Intent classification fallback used: {exc}")
        result = _fallback_intent(user_message)

    return {
        "intent": result,
        "claim_id": result.claim_id or state.get("claim_id"),
        "policy_number": result.policy_number or state.get("policy_number"),
        "completed_agents": [],
        "supervisor_steps": 0,
        "findings": {},
        "errors": errors,
    }


def _fallback_route(state):
    completed = set(state.get("completed_agents", []))
    intent_name = state["intent"].intent if state.get("intent") else "general_help"

    if (state.get("claim_id") or state.get("policy_number") or intent_name in {"claim_status", "claim_assessment", "account_inquiry"}) and "claim" not in completed:
        return SupervisorDecision(next_agent="claim", task_instruction="Investigate claim, account, coverage, and estimate.", reason="Claim/account pending.")
    if intent_name in {"policy_question", "claim_assessment"} and "policy" not in completed:
        return SupervisorDecision(next_agent="policy", task_instruction="Retrieve policy/SOP wording with citations.", reason="Policy evidence pending.")

    assessment = state.get("claim_assessment")
    if assessment and assessment.coverage_status in {"needs_review", "not_covered"} and state.get("user_role") == "claim_officer" and "human" not in completed:
        return SupervisorDecision(next_agent="human", task_instruction="Route to Claim Officer for review.", reason="Human review required.")

    return SupervisorDecision(next_agent="finish", task_instruction="Coordinator generates final response.", reason="All tasks complete.")


def run_supervisor(state, llm=None):
    """Classify intent on turn entry, then route dynamically between specialists and coordinator."""
    updates = {}
    working = dict(state)

    # Classify intent only on the first supervisor pass of a turn.
    is_new_turn = state.get("supervisor_steps") is None or (
        state.get("supervisor_steps", 0) == 0 and state.get("intent") is None and not state.get("completed_agents")
    )
    if is_new_turn:
        intent_updates = classify_intent(state, llm=llm)
        updates.update(intent_updates)
        working.update(intent_updates)

    steps = working.get("supervisor_steps", 0)
    completed = list(working.get("completed_agents", []))
    errors = list(working.get("errors", []))

    if steps >= settings.MAX_SUPERVISOR_STEPS:
        decision = SupervisorDecision(next_agent="finish", task_instruction="Max steps reached.", reason=f"Enforced MAX_SUPERVISOR_STEPS={settings.MAX_SUPERVISOR_STEPS}.")
        updates.update({"supervisor_decision": decision, "next_agent": "finish", "supervisor_steps": steps + 1, "errors": errors})
        return updates

    intent_obj = working.get("intent")
    prompt = (
        "You are the Supervisor Agent for KnowledgeHub.\n"
        "Choose the next route from: claim, policy, human, finish.\n"
        "(Note: 'claim' handles both claim investigation and policy account lookup.)\n"
        f"Already completed agents (DO NOT repeat these): {completed}\n"
        f"Available findings keys: {list((working.get('findings') or {}).keys())}\n"
        f"User role: {working.get('user_role', 'customer')}\n"
        f"Intent: {intent_obj.intent if intent_obj else 'unknown'} | claim_id={working.get('claim_id')} | policy_number={working.get('policy_number')}\n"
        f"User message: {working.get('user_message', '')}\n\n"
        "Rules: Never pick an agent in completed_agents. Pick 'human' only for Claim Officer review. Pick 'finish' when done."
    )

    try:
        model = llm or get_gemini_llm()
        decision = model.with_structured_output(SupervisorDecision).invoke(prompt)
    except Exception as exc:
        errors.append(f"Supervisor fallback used: {exc}")
        decision = _fallback_route(working)

    if decision.next_agent == "account":
        decision = decision.model_copy(update={"next_agent": "claim"})
    if decision.next_agent in completed:
        decision = SupervisorDecision(next_agent="finish", task_instruction="Prevented duplicate specialist run.", reason=f"'{decision.next_agent}' already completed.")

    updates.update({"supervisor_decision": decision, "next_agent": decision.next_agent, "supervisor_steps": steps + 1, "errors": errors})
    return updates
