"""Claim Specialist: claim lookup, account lookup, deterministic coverage, and repair estimates."""

from src.agents.schemas import AccountSummary, ClaimAssessment
from src.tools.data_tools import (
    calculate_repair_estimate,
    get_claim_details,
    get_policy_details,
    lookup_policy_coverage,
)


def run_claim_specialist(state, llm=None):
    """Investigate claim and policy account using deterministic JSON tools."""
    completed = list(state.get("completed_agents", []))
    findings = dict(state.get("findings", {}))
    errors = list(state.get("errors", []))
    claim_id = state.get("claim_id") or ""
    policy_number = state.get("policy_number")

    claim_record = dict(state.get("claim_record") or {})
    policy_record = dict(state.get("policy_record") or {})

    if claim_id:
        claim_resp = get_claim_details.invoke({"claim_id": claim_id})
        if claim_resp.get("status") != "ok":
            err_msg = claim_resp.get("message", "Claim lookup failed.")
            errors.append(err_msg)
            assessment = ClaimAssessment(claim_id=claim_id, coverage_status="unknown", summary=err_msg)
        else:
            claim_record = claim_resp["claim"]
            policy_number = claim_record.get("policy_number") or policy_number

            cov_resp = lookup_policy_coverage.invoke({
                "policy_number": policy_number or "",
                "incident_date": claim_record.get("incident_date") or "",
                "damage_type": claim_record.get("damage_type") or "",
            })
            coverage_status = cov_resp.get("coverage_status", "needs_review") if cov_resp.get("status") == "ok" else "unknown"
            if coverage_status not in {"covered", "not_covered", "needs_review", "unknown"}:
                coverage_status = "needs_review"

            est_resp = calculate_repair_estimate.invoke({
                "damage_type": claim_record.get("damage_type") or "",
                "vehicle_type": claim_record.get("vehicle_type") or "",
                "severity": claim_record.get("severity") or "",
            })
            est_amount = float(est_resp.get("total_estimate_inr", 0.0)) if est_resp.get("status") == "ok" else 0.0
            cov_reason = cov_resp.get("reason", cov_resp.get("message", "Coverage checked."))
            assessment = ClaimAssessment(
                claim_id=claim_record["claim_id"],
                coverage_status=coverage_status,
                estimated_repair_inr=est_amount,
                evidence_present=claim_record.get("evidence_present", []),
                evidence_missing=claim_record.get("evidence_missing", []),
                summary=(
                    f"Claim {claim_record['claim_id']} ({claim_record.get('damage_type')}, "
                    f"{claim_record.get('claim_status')}): coverage={coverage_status} ({cov_reason}) "
                    f"Indicative estimate: INR {est_amount:,.2f}."
                ),
            )
    else:
        assessment = ClaimAssessment(claim_id="UNKNOWN", coverage_status="unknown", summary="No claim ID was provided in the request.")

    if policy_number:
        pol_resp = get_policy_details.invoke({"policy_number": policy_number})
        if pol_resp.get("status") == "ok":
            policy_record = pol_resp["policy"]
            account_summary = AccountSummary(
                policy_number=policy_record["policy_number"],
                policy_status=policy_record.get("status", "unknown"),
                claim_ids=[claim_id] if claim_id else [],
                summary=(
                    f"Policy {policy_record['policy_number']} ({policy_record.get('policy_type')}) is "
                    f"{policy_record.get('status')} from {policy_record.get('effective_date')} to "
                    f"{policy_record.get('expiry_date')}. IDV: INR {policy_record.get('insured_declared_value', 0):,}, "
                    f"Deductible: INR {policy_record.get('deductible_inr', 0):,}."
                ),
            )
        else:
            err_msg = pol_resp.get("message", "Policy lookup failed.")
            errors.append(err_msg)
            account_summary = AccountSummary(policy_number=policy_number, policy_status="unknown", summary=err_msg)
    else:
        account_summary = AccountSummary(policy_number=None, policy_status="unknown", claim_ids=[claim_id] if claim_id else [], summary="No policy number was available.")

    findings["claim"] = assessment.model_dump()
    findings["account"] = account_summary.model_dump()
    if "claim" not in completed:
        completed.append("claim")

    return {
        "claim_record": claim_record,
        "policy_record": policy_record,
        "policy_number": policy_number,
        "claim_assessment": assessment,
        "account_summary": account_summary,
        "findings": findings,
        "completed_agents": completed,
        "errors": errors,
    }
