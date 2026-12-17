"""Unit tests for input validation and authorization guardrails."""

from src.tools import check_claim_action_permission, validate_claim_id, validate_role


def test_claim_id_validation():
    assert validate_claim_id("clm-1004") == {"valid": True, "claim_id": "CLM-1004"}
    bad = validate_claim_id("1234")
    assert bad["valid"] is False
    assert bad["error"] == "INVALID_CLAIM_ID"


def test_role_validation():
    assert validate_role("customer")["valid"] is True
    assert validate_role("claim_officer")["valid"] is True
    assert validate_role("admin")["valid"] is False


def test_unauthorized_approval_blocked():
    cust_res = check_claim_action_permission("customer", "approve_claim", authenticated_role="customer")
    assert cust_res["allowed"] is False
    assert cust_res["error"] == "UNAUTHORIZED_ACTION"

    spoof_res = check_claim_action_permission("claim_officer", "approve_claim", authenticated_role=None)
    assert spoof_res["allowed"] is False
    assert spoof_res["error"] == "UNAUTHORIZED_ACTION"

    auth_res = check_claim_action_permission("claim_officer", "approve_claim", authenticated_role="claim_officer")
    assert auth_res["allowed"] is True
    assert auth_res["advisory_only"] is True
