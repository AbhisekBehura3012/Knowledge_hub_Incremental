"""Shared LangGraph state definition."""

from typing import Annotated, Any, Literal, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from src.agents.schemas import (
    AccountSummary,
    ClaimAssessment,
    ClaimReport,
    FinalResponse,
    IntentClassification,
    OfficerDecision,
    PolicyAnalysis,
    ReviewerDecision,
    SupervisorDecision,
)


class HelpdeskState(TypedDict, total=False):
    user_message: str
    customer_id: str
    thread_id: str
    user_role: Literal["customer", "claim_officer", "reviewer"]
    intent: IntentClassification
    claim_id: str | None
    policy_number: str | None
    claim_record: dict[str, Any]
    policy_record: dict[str, Any]
    retrieved_documents: list[dict[str, Any]]
    findings: dict[str, Any]
    claim_assessment: ClaimAssessment
    policy_analysis: PolicyAnalysis
    account_summary: AccountSummary
    completed_agents: list[str]
    next_agent: Literal["claim", "policy", "account", "human", "finish"]
    supervisor_decision: SupervisorDecision
    supervisor_steps: int
    officer_decision: OfficerDecision
    claim_report: ClaimReport
    reviewer_decision: ReviewerDecision
    report_status: str
    audit_trail: list[dict[str, Any]]
    final_answer: FinalResponse
    errors: list[str]
    messages: Annotated[list[AnyMessage], add_messages]
    long_term_memory: dict[str, str]
