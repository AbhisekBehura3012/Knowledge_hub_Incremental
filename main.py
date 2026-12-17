"""Terminal entry point for KnowledgeHub with SQLite checkpointing and streaming."""

from contextlib import contextmanager
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from src.config import settings
from src.memory import ConsoleObservabilityCallback, create_memory_store, get_customer_preferences
from src.workflows import build_graph

ALLOWED_SCHEMA_MODULES = [
    ("src.agents.schemas", "IntentClassification"),
    ("src.agents.schemas", "SupervisorDecision"),
    ("src.agents.schemas", "ClaimAssessment"),
    ("src.agents.schemas", "PolicyAnalysis"),
    ("src.agents.schemas", "AccountSummary"),
    ("src.agents.schemas", "FinalResponse"),
    ("src.agents.schemas", "OfficerDecision"),
    ("src.agents.schemas", "ClaimReport"),
    ("src.agents.schemas", "ReviewerDecision"),
]


@contextmanager
def get_sqlite_checkpointer(db_path=None):
    target = Path(db_path or settings.CHECKPOINTS_DB_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(target)) as saver:
        saver.serde = JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_SCHEMA_MODULES)
        yield saver


def run_turn(graph, user_message, customer_id, thread_id, user_role="customer", store=None):
    callback = ConsoleObservabilityCallback()
    config = {"configurable": {"thread_id": thread_id}, "callbacks": [callback]}
    payload = {
        "user_message": user_message,
        "customer_id": customer_id,
        "thread_id": thread_id,
        "user_role": user_role,
        "long_term_memory": get_customer_preferences(store, customer_id),
        "intent": None,
        "completed_agents": [],
        "supervisor_steps": 0,
        "messages": [HumanMessage(content=user_message)],
    }

    interrupted, interrupt_info = False, None
    for update in graph.stream(payload, config=config, stream_mode="updates"):
        for node_name, node_output in update.items():
            if node_name == "__interrupt__":
                interrupted, interrupt_info = True, node_output
                print("[Interrupt] Paused for human Claim Officer review.")
            else:
                print(f"[Node] {node_name}")

    callback.print_summary()
    snapshot = graph.get_state(config)
    return {"interrupted": interrupted, "interrupt_info": interrupt_info, "observability": callback.summary(), "state": snapshot.values if snapshot else {}}


def resume_human_review(graph, thread_id, decision, reviewer_notes, evidence_reviewed=None, authenticated_role=None):
    config = {"configurable": {"thread_id": thread_id}}
    resume_payload = {"decision": decision, "reviewer_notes": reviewer_notes, "evidence_reviewed": evidence_reviewed or [], "authenticated_role": authenticated_role}
    for update in graph.stream(Command(resume=resume_payload), config=config, stream_mode="updates"):
        for node_name in update:
            print(f"[Node] {node_name}")
    snapshot = graph.get_state(config)
    return {"state": snapshot.values if snapshot else {}}


def display_response(result):
    if result.get("interrupted"):
        print("\n--- HUMAN REVIEW REQUIRED ---\nThis claim is paused for an authenticated Claim Officer decision.\nIn the live terminal (no auth backend), officer approval is disabled.\n-----------------------------\n")
        return
    state = result.get("state", {})
    final = state.get("final_answer")
    print("\n--- KNOWLEDGEHUB RESPONSE ---")
    if final:
        print(f"Subject   : {final.subject}\nMessage   : {final.message}\nCitations : {', '.join(final.citations) if final.citations else 'None'}")
    else:
        print("No final response was generated.")
    if state.get("errors"):
        print(f"Notices   : {len(state['errors'])} warning(s) logged.")
    print("-----------------------------\n")


def main():
    try:
        settings.validate_api_key()
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        return

    print("=== KnowledgeHub Motor Claims Assistant ===")
    role_input = input("Role (customer / claim_officer) [customer]: ").strip().lower() or "customer"
    if role_input not in {"customer", "claim_officer"}:
        role_input = "customer"
    if role_input == "claim_officer":
        print("Note: No trusted authentication exists in the live terminal, so Claim Officer approval/resume is disabled here.")

    customer_id = input("Customer ID [CUST-001]: ").strip() or "CUST-001"
    thread_id = input("Thread ID [thread-001]: ").strip() or "thread-001"

    with get_sqlite_checkpointer() as checkpointer:
        store = create_memory_store()
        graph = build_graph(checkpointer=checkpointer, store=store)
        print("Type your question (or 'exit' to quit).\n")
        while True:
            msg = input("You: ").strip()
            if not msg:
                continue
            if msg.lower() in {"exit", "quit"}:
                print("Goodbye!")
                break
            try:
                display_response(run_turn(graph, msg, customer_id, thread_id, role_input, store))
            except Exception as exc:
                print(f"Request failed gracefully: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
