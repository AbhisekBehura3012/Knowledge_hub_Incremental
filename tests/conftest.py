"""Shared Pytest fixtures and offline mocks for KnowledgeHub."""

import hashlib
import pytest
from langchain_core.embeddings import Embeddings

from src.agents.schemas import (
    FinalResponse,
    IntentClassification,
    PolicyAnalysis,
    SupervisorDecision,
)


class _MockRunnable:
    def __init__(self, schema, handler):
        self.schema = schema
        self.handler = handler

    def invoke(self, prompt):
        return self.handler(self.schema, prompt)


class MockGeminiLLM:
    """Deterministic mock for ChatGoogleGenerativeAI.with_structured_output()."""

    def __init__(self, handler):
        self.handler = handler

    def with_structured_output(self, schema):
        return _MockRunnable(schema, self.handler)


class OfflineTestEmbeddings(Embeddings):
    """Deterministic offline embeddings for ChromaDB tests without network access."""

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * 32
        for token in text.lower().split():
            idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % 32
            vec[idx] += 1.0
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def default_mock_handler(schema, prompt: str):
    if schema is IntentClassification:
        if "CLM-9999" in prompt:
            return IntentClassification(intent="claim_assessment", claim_id="CLM-9999", summary="Unknown claim")
        if "CLM-1004" in prompt:
            return IntentClassification(
                intent="claim_assessment",
                claim_id="CLM-1004",
                policy_number="POLICY-5004",
                summary="Assess CLM-1004",
            )
        if "POLICY-5001" in prompt:
            return IntentClassification(intent="account_inquiry", policy_number="POLICY-5001", summary="Account check")
        return IntentClassification(intent="policy_question", summary="Policy question")

    if schema is SupervisorDecision:
        if "Already completed agents (DO NOT repeat these): []" in prompt:
            if "CLM-1004" in prompt or "CLM-9999" in prompt or "POLICY-5001" in prompt:
                return SupervisorDecision(next_agent="claim", task_instruction="Check claim and account", reason="Claim/account")
            return SupervisorDecision(next_agent="policy", task_instruction="Check policy", reason="Policy")
        if "User role: claim_officer" in prompt and "['claim']" in prompt:
            return SupervisorDecision(next_agent="human", task_instruction="Officer review", reason="HITL")
        return SupervisorDecision(next_agent="finish", task_instruction="Finish", reason="Done")

    if schema is PolicyAnalysis:
        return PolicyAnalysis(answer="Comprehensive policy covers accidental damage.", citations=["POL-001"])

    if schema is FinalResponse:
        return FinalResponse(
            subject="KnowledgeHub Summary",
            message="Assessment complete.",
            citations=["POL-001"],
            requires_human_review=False,
        )
    raise ValueError(f"Unexpected schema: {schema}")


@pytest.fixture
def mock_llm():
    return MockGeminiLLM(default_mock_handler)


@pytest.fixture
def offline_embeddings():
    return OfflineTestEmbeddings()
