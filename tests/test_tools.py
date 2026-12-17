"""Unit tests for deterministic dataset tools."""

from src.tools import (
    calculate_repair_estimate,
    get_claim_details,
    get_policy_details,
    lookup_policy_coverage,
)


def test_valid_claim_lookup():
    res = get_claim_details.invoke({"claim_id": "CLM-1004"})
    assert res["status"] == "ok"
    assert res["claim"]["claim_id"] == "CLM-1004"
    assert res["claim"]["policy_number"] == "POLICY-5004"


def test_invalid_or_unknown_claim_lookup():
    unknown = get_claim_details.invoke({"claim_id": "CLM-9999"})
    assert unknown["status"] == "error"
    assert unknown["error"] == "CLAIM_NOT_FOUND"

    invalid = get_claim_details.invoke({"claim_id": "BAD-ID"})
    assert invalid["status"] == "error"
    assert invalid["error"] == "INVALID_CLAIM_ID"


def test_policy_lookup_and_coverage():
    pol = get_policy_details.invoke({"policy_number": "POLICY-5004"})
    assert pol["status"] == "ok"
    assert pol["policy"]["status"] == "active"

    cov_review = lookup_policy_coverage.invoke(
        {"policy_number": "POLICY-5004", "incident_date": "2026-10-18", "damage_type": "front_bumper"}
    )
    assert cov_review["coverage_status"] == "needs_review"

    cov_expired = lookup_policy_coverage.invoke(
        {"policy_number": "POLICY-5005", "incident_date": "2026-02-12", "damage_type": "side_mirror"}
    )
    assert cov_expired["coverage_status"] == "not_covered"


def test_repair_calculation_and_validation_error():
    est = calculate_repair_estimate.invoke(
        {"damage_type": "front_bumper", "vehicle_type": "hatchback", "severity": "moderate"}
    )
    assert est["status"] == "ok"
    assert est["total_estimate_inr"] == 29500.0

    bad = calculate_repair_estimate.invoke(
        {"damage_type": "unknown_part", "vehicle_type": "hatchback", "severity": "moderate"}
    )
    assert bad["status"] == "error"
    assert bad["error"] == "VALIDATION_ERROR"
