"""Input validation and role-based authorization guardrails."""

import json
import re
from pathlib import Path

from src.config import settings

VALID_ROLES = {"customer", "claim_officer", "reviewer"}
OFFICER_ACTIONS = {"submit_report", "human_review", "view_historical_claims", "approve_claim", "reject_claim"}
REVIEWER_ACTIONS = {"approve_report", "reject_report", "request_changes"}
PRIVILEGED_ACTIONS = OFFICER_ACTIONS | REVIEWER_ACTIONS
PII_FIELDS = {"email", "phone", "ssn", "address", "bank_account", "customer_name", "dob", "license_number"}


def _check_id(value, pattern, error, label, key):
    if not isinstance(value, str) or not value.strip():
        return {"valid": False, "error": error, "message": f"{label} must be a non-empty string."}
    normalized = value.strip().upper()
    if not re.fullmatch(pattern, normalized):
        return {"valid": False, "error": error, "message": f"{label} '{value}' has invalid format."}
    return {"valid": True, key: normalized}


def validate_claim_id(claim_id):
    return _check_id(claim_id, r"CLM-\d{4}", "INVALID_CLAIM_ID", "Claim ID", "claim_id")


def validate_policy_number(policy_number):
    return _check_id(policy_number, r"POLICY-\d{4}", "INVALID_POLICY_NUMBER", "Policy number", "policy_number")


def validate_role(role):
    if not isinstance(role, str) or not role.strip():
        return {"valid": False, "error": "INVALID_ROLE", "message": "Role must be a non-empty string."}
    normalized = role.strip().lower()
    if normalized not in VALID_ROLES:
        return {"valid": False, "error": "INVALID_ROLE", "message": f"Unsupported role '{role}'."}
    return {"valid": True, "role": normalized}


def check_claim_action_permission(user_role, action, authenticated_role=None):
    """Authorize privileged actions using authenticated_role, never user-supplied role strings."""
    role_check = validate_role(user_role)
    if not role_check["valid"]:
        return {"allowed": False, "error": role_check["error"], "message": role_check["message"]}

    act = (action or "").strip().lower()
    if act not in PRIVILEGED_ACTIONS:
        return {"allowed": True, "action": act}

    auth = validate_role(authenticated_role) if authenticated_role else {"valid": False}
    if not auth["valid"]:
        return {"allowed": False, "error": "UNAUTHORIZED_ACTION", "message": f"Action '{act}' requires an authenticated claim_officer session."}
    if act in REVIEWER_ACTIONS and auth["role"] != "reviewer":
        return {"allowed": False, "error": "UNAUTHORIZED_ACTION", "message": f"Action '{act}' requires an authenticated reviewer session."}
    if act in OFFICER_ACTIONS and auth["role"] not in {"claim_officer", "reviewer"}:
        return {"allowed": False, "error": "UNAUTHORIZED_ACTION", "message": f"Role '{authenticated_role}' is not authorized for '{act}'."}
    if act in {"approve_claim", "reject_claim"}:
        return {"allowed": True, "advisory_only": True, "action": act, "message": "Authorized for HITL decision recording."}
    return {"allowed": True, "action": act}


def verify_synthetic_dataset(claims_path=None):
    """Confirm the dataset is the approved synthetic demonstration file with no private PII fields."""
    target = Path(claims_path or settings.CLAIMS_PATH).resolve()
    data_root = settings.DATA.resolve()
    if data_root not in target.parents or not target.exists():
        return {"allowed": False, "error": "NON_SYNTHETIC_DATASET", "message": "Anonymous access requires the approved synthetic dataset."}
    try:
        records = json.loads(target.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"allowed": False, "error": "DATASET_UNREADABLE", "message": "Unable to verify synthetic demonstration dataset."}
    if not isinstance(records, list):
        return {"allowed": False, "error": "NON_SYNTHETIC_DATASET", "message": "Claims dataset format is invalid."}
    for rec in records:
        if not isinstance(rec, dict) or PII_FIELDS.intersection(rec.keys()):
            return {"allowed": False, "error": "NON_SYNTHETIC_DATASET", "message": "Private PII detected; anonymous access denied."}
    return {"allowed": True}
