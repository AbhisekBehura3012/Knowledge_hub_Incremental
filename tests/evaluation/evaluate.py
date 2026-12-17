"""Combined golden dataset evaluation for Intent, Supervisor, and RAG retrieval."""

import hashlib
import json
import tempfile
import time
from pathlib import Path

from langchain_core.embeddings import Embeddings

from src.agents.schemas import ClaimAssessment, IntentClassification, SupervisorDecision
from src.agents.supervisor import run_supervisor
from src.config import settings
from src.ingestion import ingest_documents
from src.retrieval import retrieve_documents
from tests.evaluation.evaluate_intent import evaluate_intent

DEFAULT_CASES_PATH = Path(__file__).resolve().parent / "test_cases.json"
DEFAULT_REPORT_PATH = settings.ROOT / "reports" / "evaluation_report.json"


class _MockSupervisorRunnable:
    def invoke(self, prompt):
        if "Already completed agents (DO NOT repeat these): []" in prompt:
            if "claim_assessment" in prompt:
                return SupervisorDecision(next_agent="claim", task_instruction="Check claim", reason="Claim")
            if "policy_question" in prompt:
                return SupervisorDecision(next_agent="policy", task_instruction="Check policy", reason="Policy")
            if "account_inquiry" in prompt:
                return SupervisorDecision(next_agent="account", task_instruction="Check account", reason="Account")
        if "User role: claim_officer" in prompt and "['claim', 'account']" in prompt:
            return SupervisorDecision(next_agent="human", task_instruction="Officer review", reason="HITL")
        return SupervisorDecision(next_agent="finish", task_instruction="Finish", reason="Done")


class _MockSupervisorLLM:
    def with_structured_output(self, schema):
        return _MockSupervisorRunnable()


class _OfflineTestEmbeddings(Embeddings):
    def _vec(self, text):
        vec = [0.0] * 32
        for token in text.lower().split():
            vec[int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % 32] += 1.0
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def _summarize(mode, total, passed, failed, api_errors, latencies, details):
    evaluated = passed + failed
    return {
        "mode": mode, "total": total, "passed": passed, "failed": failed, "api_errors": api_errors,
        "accuracy_pct": round((passed / evaluated) * 100, 2) if evaluated else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "details": details,
    }


def evaluate_supervisor(use_mock=None):
    cases = json.loads(DEFAULT_CASES_PATH.read_text(encoding="utf-8")).get("supervisor_cases", [])
    mock_mode = (not bool(settings.GOOGLE_API_KEY)) if use_mock is None else use_mock
    llm = _MockSupervisorLLM() if mock_mode else None

    passed = failed = api_errors = 0
    latencies, details = [], []
    for case in cases:
        state = {
            "user_message": case["user_message"],
            "intent": IntentClassification(intent=case["intent"], claim_id=case.get("claim_id"), summary="eval"),
            "claim_id": case.get("claim_id"),
            "policy_number": case.get("policy_number"),
            "user_role": case.get("user_role", "customer"),
            "completed_agents": case.get("completed_agents", []),
            "supervisor_steps": len(case.get("completed_agents", [])),
            "findings": {},
        }
        if case.get("coverage_status"):
            state["claim_assessment"] = ClaimAssessment(claim_id=case["claim_id"] or "CLM-1004", coverage_status=case["coverage_status"], summary="eval")

        t0 = time.perf_counter()
        result = run_supervisor(state, llm=llm)
        latencies.append(round((time.perf_counter() - t0) * 1000, 2))
        if result.get("errors"):
            api_errors += 1
            details.append({"id": case["id"], "status": "api_error", "error": result["errors"][-1]})
            continue
        expected = "claim" if case["expected_next_agent"] == "account" else case["expected_next_agent"]
        ok = result["next_agent"] == expected
        passed += int(ok)
        failed += int(not ok)
        details.append({"id": case["id"], "status": "passed" if ok else "failed", "expected": expected, "predicted": result["next_agent"]})

    return _summarize("mock" if mock_mode else "live", len(cases), passed, failed, api_errors, latencies, details)


def evaluate_rag(use_mock=None):
    questions = json.loads((settings.DATA / "evaluation" / "rag_golden_questions.json").read_text(encoding="utf-8"))
    answerable = [q for q in questions if not q.get("unanswerable") and q.get("expected_sources")]
    mock_mode = (not bool(settings.GOOGLE_API_KEY)) if use_mock is None else use_mock
    emb = _OfflineTestEmbeddings() if mock_mode else None

    passed = failed = api_errors = 0
    latencies, details = [], []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        chroma_dir = Path(tmp) / "eval_chroma"
        ing = ingest_documents(persist_directory=chroma_dir, embedding_function=emb)
        if ing.get("status") == "error":
            return {**_summarize("mock" if mock_mode else "live", len(answerable), 0, 0, len(answerable), [], []), "error": ing.get("message")}
        for q in answerable:
            t0 = time.perf_counter()
            ret = retrieve_documents(q["question"], k=5, user_role="claim_officer", persist_directory=chroma_dir, embedding_function=emb)
            latencies.append(round((time.perf_counter() - t0) * 1000, 2))
            if ret.get("status") != "ok":
                api_errors += 1
                details.append({"id": q["id"], "status": "api_error", "error": ret.get("message")})
                continue
            ok = bool(set(ret.get("citations", [])) & set(q["expected_sources"]))
            passed += int(ok)
            failed += int(not ok)
            details.append({"id": q["id"], "status": "passed" if ok else "failed", "expected_any": q["expected_sources"], "retrieved": ret.get("citations", [])})

    return _summarize("mock" if mock_mode else "live", len(answerable), passed, failed, api_errors, latencies, details)


def run_all_evaluations(use_mock=None, report_path=None):
    mock_mode = (not bool(settings.GOOGLE_API_KEY)) if use_mock is None else use_mock
    report = {
        "mode": "mock" if mock_mode else "live",
        "disclaimer": "Mocked/offline evaluation verifies plumbing and deterministic logic only.",
        "intent": evaluate_intent(use_mock=use_mock),
        "supervisor": evaluate_supervisor(use_mock=use_mock),
        "rag": evaluate_rag(use_mock=use_mock),
    }
    target = report_path or DEFAULT_REPORT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = run_all_evaluations()
    for sec in ("intent", "supervisor", "rag"):
        s = summary[sec]
        print(f"[{sec.upper()} | mode={s['mode']}] total={s['total']} passed={s['passed']} failed={s['failed']} api_errors={s['api_errors']} accuracy={s['accuracy_pct']}% avg_latency={s['avg_latency_ms']}ms")
