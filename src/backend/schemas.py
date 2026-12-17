"""Pydantic request and response schemas for the KnowledgeHub FastAPI backend."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3)
    password: str = Field(min_length=6)
    customer_id: str = "CUST-001"


class UserInfo(BaseModel):
    username: str
    role: Literal["customer", "claim_officer", "reviewer"]
    customer_id: str | None = None


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserInfo


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    thread_id: str = Field(default="thread-001", min_length=1)
    customer_id: str | None = None


class ChatResponse(BaseModel):
    thread_id: str
    interrupted: bool = False
    interrupt_info: Any = None
    subject: str | None = None
    message: str | None = None
    citations: list[str] = Field(default_factory=list)
    requires_human_review: bool = False
    errors: list[str] = Field(default_factory=list)


class ResumeReviewRequest(BaseModel):
    decision: Literal["approved", "rejected", "request_more_information"]
    reviewer_notes: str = Field(min_length=1)
    evidence_reviewed: list[str] = Field(default_factory=list)
    claim_id: str | None = None


class PreferenceRequest(BaseModel):
    key: str = Field(min_length=1)
    value: str = Field(min_length=1)


class GenerateDraftRequest(BaseModel):
    claim_id: str = Field(min_length=1)
    use_rag: bool = True


class SubmitReportRequest(BaseModel):
    report_id: str = Field(min_length=1)
    report_version: int = Field(default=1, ge=1)
    claim_id: str = Field(min_length=1)
    policy_number: str | None = None
    incident_summary: str = Field(min_length=1)
    coverage_status: Literal["covered", "not_covered", "needs_review", "unknown"]
    estimated_repair_inr: float = Field(default=0.0, ge=0)
    evidence_present: list[str] = Field(default_factory=list)
    evidence_missing: list[str] = Field(default_factory=list)
    policy_citations: list[str] = Field(default_factory=list)
    officer_recommendation: str = ""
    officer_notes: str = ""
    report_status: Literal["draft", "submitted_for_review", "changes_requested", "approved", "rejected"] = "submitted_for_review"
    is_demo: bool = False


class ReviewerDecisionRequest(BaseModel):
    report_version: int = Field(default=1, ge=1)
    claim_id: str = Field(min_length=1)
    decision: Literal["approved", "rejected", "request_changes"]
    confirmed_coverage_status: Literal["covered", "not_covered", "requires_further_review"] | None = None
    comments: str = Field(min_length=1)
    is_demo: bool = False
