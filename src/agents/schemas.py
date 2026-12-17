"""Pydantic structured output models for KnowledgeHub."""

from typing import Literal
from pydantic import BaseModel, Field


class IntentClassification(BaseModel):
    intent: Literal["claim_status", "claim_assessment", "policy_question", "account_inquiry", "general_help"]
    claim_id: str | None = None
    policy_number: str | None = None
    summary: str


class SupervisorDecision(BaseModel):
    next_agent: Literal["claim", "policy", "account", "human", "finish"]
    task_instruction: str
    reason: str


class ClaimAssessment(BaseModel):
    claim_id: str
    coverage_status: Literal["covered", "not_covered", "needs_review", "unknown"]
    estimated_repair_inr: float = Field(default=0.0, ge=0)
    evidence_present: list[str] = Field(default_factory=list)
    evidence_missing: list[str] = Field(default_factory=list)
    summary: str


class PolicyAnalysis(BaseModel):
    answer: str
    policy_number: str | None = None
    citations: list[str] = Field(default_factory=list)
    evidence_snippets: list[str] = Field(default_factory=list)


class AccountSummary(BaseModel):
    policy_number: str | None = None
    policy_status: str = "unknown"
    claim_ids: list[str] = Field(default_factory=list)
    summary: str


class FinalResponse(BaseModel):
    subject: str
    message: str
    citations: list[str] = Field(default_factory=list)
    requires_human_review: bool = False


class OfficerDecision(BaseModel):
    claim_id: str
    decision: Literal["approved", "rejected", "request_more_information"]
    reviewer_notes: str
    evidence_reviewed: list[str] = Field(default_factory=list)


class ClaimReport(BaseModel):
    report_id: str
    report_version: int = Field(default=1, ge=1)
    claim_id: str
    policy_number: str | None = None
    incident_summary: str
    coverage_status: Literal["covered", "not_covered", "needs_review", "unknown"]
    estimated_repair_inr: float = Field(default=0.0, ge=0)
    evidence_present: list[str] = Field(default_factory=list)
    evidence_missing: list[str] = Field(default_factory=list)
    policy_citations: list[str] = Field(default_factory=list)
    officer_recommendation: str = ""
    officer_notes: str = ""
    report_status: Literal["draft", "submitted_for_review", "changes_requested", "approved", "rejected"] = "draft"
    confirmed_coverage_status: Literal["covered", "not_covered", "requires_further_review"] | None = None
    is_demo: bool = True


class ReviewerDecision(BaseModel):
    report_id: str
    report_version: int = Field(default=1, ge=1)
    claim_id: str
    decision: Literal["approved", "rejected", "request_changes"]
    confirmed_coverage_status: Literal["covered", "not_covered", "requires_further_review"] | None = None
    comments: str = Field(min_length=1)
    reviewer_id: str = "reviewer_demo"
    is_demo: bool = True
