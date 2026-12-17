"""Integration tests for LangGraph workflow, HITL interrupt, and unauthorized resume."""

from pathlib import Path

import main as app_main
from src.memory import create_memory_store
from src.workflows import build_graph


def test_workflow_multi_specialist_and_hitl(tmp_path: Path, mock_llm):
    db_path = tmp_path / "wf.db"
    store = create_memory_store()

    with app_main.get_sqlite_checkpointer(db_path=db_path) as cp:
        graph = build_graph(checkpointer=cp, store=store, llm=mock_llm)

        # Customer run with merged Claim Specialist (claim + account in one specialist)
        cust_res = app_main.run_turn(graph, "Assess CLM-1004", "CUST-1", "t-cust", user_role="customer", store=store)
        assert not cust_res["interrupted"]
        assert cust_res["state"]["completed_agents"] == ["claim"]
        assert "account" in cust_res["state"]["findings"]
        assert cust_res["state"]["final_answer"].subject == "KnowledgeHub Summary"

        # Claim Officer triggers interrupt
        off_res = app_main.run_turn(graph, "Assess CLM-1004", "OFF-1", "t-off", user_role="claim_officer", store=store)
        assert off_res["interrupted"] is True

        # Unauthorized resume is blocked
        unauth = app_main.resume_human_review(
            graph,
            thread_id="t-off",
            decision="approved",
            reviewer_notes="Unauthorized",
            authenticated_role=None,
        )
        assert "officer_decision" not in unauth["state"]
        assert any("authenticated claim_officer" in e for e in unauth["state"].get("errors", []))
