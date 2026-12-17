"""Intent classification evaluation against golden test cases."""

import json
import time
from pathlib import Path

from src.agents.schemas import IntentClassification
from src.agents.supervisor import classify_intent
from src.config import settings

DEFAULT_CASES_PATH = Path(__file__).resolve().parent / "test_cases.json"


class _MockIntentRunnable:
    def invoke(self, prompt):
        lower = prompt.lower()
        if "clm-1004" in lower:
            return IntentClassification(intent="claim_assessment", claim_id="CLM-1004", summary="Claim assessment")
        if "clm-1003" in lower:
            return IntentClassification(intent="claim_status", claim_id="CLM-1003", summary="Claim status")
        if "policy-5005" in lower:
            return IntentClassification(intent="account_inquiry", policy_number="POLICY-5005", summary="Account inquiry")
        if "third-party-only" in lower or "cover" in lower:
            return IntentClassification(intent="policy_question", summary="Policy question")
        return IntentClassification(intent="general_help", summary="General help")


class _MockIntentLLM:
    def with_structured_output(self, schema):
        return _MockIntentRunnable()


def evaluate_intent(use_mock=None, cases_path=None):
    cases = json.loads((cases_path or DEFAULT_CASES_PATH).read_text(encoding="utf-8")).get("intent_cases", [])
    mock_mode = (not bool(settings.GOOGLE_API_KEY)) if use_mock is None else use_mock
    llm = _MockIntentLLM() if mock_mode else None

    passed = failed = api_errors = 0
    latencies, details = [], []
    for case in cases:
        t0 = time.perf_counter()
        result = classify_intent({"user_message": case["user_message"], "messages": []}, llm=llm)
        latencies.append(round((time.perf_counter() - t0) * 1000, 2))
        if result.get("errors"):
            api_errors += 1
            details.append({"id": case["id"], "status": "api_error", "error": result["errors"][-1]})
            continue
        predicted = result["intent"].intent
        ok = predicted == case["expected_intent"]
        passed += int(ok)
        failed += int(not ok)
        details.append({"id": case["id"], "status": "passed" if ok else "failed", "expected": case["expected_intent"], "predicted": predicted})

    evaluated = passed + failed
    return {
        "mode": "mock" if mock_mode else "live",
        "total": len(cases),
        "passed": passed,
        "failed": failed,
        "api_errors": api_errors,
        "accuracy_pct": round((passed / evaluated) * 100, 2) if evaluated else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "details": details,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate_intent(), indent=2))
