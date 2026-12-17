"""Unit tests for 4-agent Supervisor, Claim Specialist, Policy Specialist, and RAG filtering."""

from pathlib import Path
from pydantic import ValidationError

from src.agents import classify_intent, run_claim_specialist, run_supervisor
from src.agents.schemas import IntentClassification, SupervisorDecision
from src.config import settings
from src.ingestion import ingest_documents
from src.retrieval import retrieve_documents


def test_intent_schema_validation(mock_llm):
    out = classify_intent({"user_message": "Assess CLM-1004", "messages": []}, llm=mock_llm)
    assert out["intent"].intent == "claim_assessment"
    assert out["claim_id"] == "CLM-1004"

    try:
        IntentClassification(intent="bad_intent", summary="x")
        raise AssertionError("Expected ValidationError")
    except ValidationError:
        pass


def test_supervisor_routing_and_step_limit(mock_llm):
    res = run_supervisor(
        {
            "user_message": "Assess CLM-1004",
            "intent": IntentClassification(intent="claim_assessment", claim_id="CLM-1004", summary="x"),
            "claim_id": "CLM-1004",
            "completed_agents": [],
            "supervisor_steps": 0,
        },
        llm=mock_llm,
    )
    assert res["next_agent"] == "claim"

    # Duplicate specialist guard
    dup_llm = type(mock_llm)(lambda s, p: SupervisorDecision(next_agent="claim", task_instruction="x", reason="y"))
    dup = run_supervisor({"user_message": "x", "completed_agents": ["claim"], "supervisor_steps": 1}, llm=dup_llm)
    assert dup["next_agent"] == "finish"

    # Step limit enforcement
    maxed = run_supervisor(
        {"user_message": "x", "completed_agents": [], "supervisor_steps": settings.MAX_SUPERVISOR_STEPS},
        llm=mock_llm,
    )
    assert maxed["next_agent"] == "finish"


def test_specialist_tool_usage():
    # Merged Claim Specialist produces both ClaimAssessment and AccountSummary
    claim_out = run_claim_specialist({"claim_id": "CLM-1004", "completed_agents": [], "findings": {}, "errors": []})
    assert claim_out["claim_assessment"].coverage_status == "needs_review"
    assert claim_out["claim_assessment"].estimated_repair_inr == 29500.0
    assert claim_out["account_summary"].policy_number == "POLICY-5004"
    assert claim_out["account_summary"].policy_status == "active"


def test_rag_access_filtering(tmp_path: Path, offline_embeddings):
    chroma_dir = tmp_path / "chroma"
    ingest_res = ingest_documents(persist_directory=chroma_dir, embedding_function=offline_embeddings)
    assert ingest_res["status"] == "ok"

    cust_hits = retrieve_documents(
        query="HIST-001 historical claim outcome",
        k=10,
        user_role="customer",
        persist_directory=chroma_dir,
        embedding_function=offline_embeddings,
    )
    assert all(r["access_level"] == "shared" for r in cust_hits["results"])

    officer_hits = retrieve_documents(
        query="HIST-001 historical claim outcome",
        k=10,
        user_role="claim_officer",
        persist_directory=chroma_dir,
        embedding_function=offline_embeddings,
    )
    assert any(r["access_level"] == "claims_reviewer" for r in officer_hits["results"])
