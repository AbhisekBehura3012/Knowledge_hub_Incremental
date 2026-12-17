"""Deterministic JSON dataset lookup and calculation tools."""

import json
from langchain_core.tools import tool

from src.config import settings
from src.tools.guardrails import validate_claim_id, validate_policy_number


def _load_json(path):
    if not path.exists():
        return None, {"status": "error", "error": "FILE_NOT_FOUND", "message": f"Dataset file not found: {path}"}
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except json.JSONDecodeError as exc:
        return None, {"status": "error", "error": "MALFORMED_JSON", "message": f"Malformed JSON in {path.name}: {exc}"}
    except OSError as exc:
        return None, {"status": "error", "error": "READ_ERROR", "message": f"Could not read {path.name}: {exc}"}


def _find_record(records, key, value):
    if not isinstance(records, list):
        return None
    return next((r for r in records if isinstance(r, dict) and str(r.get(key, "")).strip().upper() == value), None)


@tool
def get_claim_details(claim_id: str) -> dict:
    """Look up a motor claim record by claim_id in claims.json."""
    check = validate_claim_id(claim_id)
    if not check["valid"]:
        return {"status": "error", "error": check["error"], "message": check["message"]}
    claims, err = _load_json(settings.CLAIMS_PATH)
    if err:
        return err
    rec = _find_record(claims, "claim_id", check["claim_id"])
    if not rec:
        return {"status": "error", "error": "CLAIM_NOT_FOUND", "claim_id": check["claim_id"], "message": f"No claim found with ID {check['claim_id']}."}
    defaults = {
        "claim_status": "unknown", "vehicle_type": "unknown", "damage_type": "unknown",
        "severity": "unknown", "reported_description": "", "estimated_damage_amount": 0,
        "assigned_team": "unassigned", "evidence_present": [], "evidence_missing": [],
    }
    return {"status": "ok", "claim": {**defaults, **{k: v for k, v in rec.items() if v is not None}}}


@tool
def get_policy_details(policy_number: str) -> dict:
    """Look up a policy record by policy_number in policies.json."""
    check = validate_policy_number(policy_number)
    if not check["valid"]:
        return {"status": "error", "error": check["error"], "message": check["message"]}
    policies, err = _load_json(settings.POLICIES_PATH)
    if err:
        return err
    rec = _find_record(policies, "policy_number", check["policy_number"])
    if not rec:
        return {"status": "error", "error": "POLICY_NOT_FOUND", "policy_number": check["policy_number"], "message": f"No policy found with number {check['policy_number']}."}
    defaults = {"policy_type": "unknown", "insured_declared_value": 0, "deductible_inr": 0, "status": "unknown"}
    return {"status": "ok", "policy": {**defaults, **rec}}


@tool
def lookup_policy_coverage(policy_number: str, incident_date: str, damage_type: str) -> dict:
    """Deterministically evaluate coverage status using policies.json and coverage_rules.json."""
    pol_resp = get_policy_details.invoke({"policy_number": policy_number})
    if pol_resp.get("status") != "ok":
        return pol_resp
    rules_data, err = _load_json(settings.COVERAGE_RULES_PATH)
    if err:
        return err

    pol = pol_resp["policy"]
    rules = {r["rule_id"]: r for r in (rules_data.get("rules", []) if isinstance(rules_data, dict) else []) if isinstance(r, dict) and "rule_id" in r}
    eff, exp, cancelled = pol.get("effective_date") or "", pol.get("expiry_date") or "", pol.get("cancelled_effective_date")
    dmg = (damage_type or "").strip().lower()

    # Deterministic business rules take precedence over any LLM interpretation.
    rule_id, default_status, default_reason = "OD-ACC-001", "needs_review", "Potential own-damage cover; inspection required."
    if pol.get("status") == "expired" or (eff and incident_date < eff) or (exp and incident_date > exp):
        rule_id, default_status, default_reason = "PERIOD-001", "not_covered", "Incident is outside recorded policy period."
    elif pol.get("status") == "cancelled" or (cancelled and incident_date >= cancelled):
        rule_id, default_status, default_reason = "CANCEL-001", "not_covered", "Policy was cancelled before the incident date."
    elif pol.get("policy_type") == "third_party_only":
        rule_id, default_status, default_reason = "TP-OWN-001", "not_covered", "Third-party-only wording excludes own-vehicle damage."
    elif dmg in {"engine_failure", "wear_and_tear", "mechanical_breakdown"}:
        rule_id, default_status, default_reason = "WEAR-001", "not_covered", "Mechanical breakdown or wear and tear is excluded."
    elif dmg == "theft":
        rule_id, default_status, default_reason = "THEFT-001", "needs_review", "Authority report and required evidence must be checked."
    elif dmg == "fire_damage":
        rule_id, default_status, default_reason = "FIRE-001", "needs_review", "Cause and supporting authority evidence require investigation."

    rule = rules.get(rule_id, {})
    return {
        "status": "ok",
        "policy_number": pol["policy_number"],
        "policy_type": pol["policy_type"],
        "coverage_status": rule.get("result", default_status),
        "rule_id": rule_id,
        "reason": rule.get("reason", default_reason),
    }


@tool
def calculate_repair_estimate(damage_type: str, vehicle_type: str, severity: str) -> dict:
    """Deterministically calculate an indicative repair estimate using rate_card.json."""
    rc, err = _load_json(settings.RATE_CARD_PATH)
    if err:
        return err
    if not isinstance(rc, dict):
        return {"status": "error", "error": "MALFORMED_JSON", "message": "Rate card must be a JSON object."}

    dmg_types, rates, mults = rc.get("damage_types", {}), rc.get("labour_rate_per_hour", {}), rc.get("severity_multiplier", {})
    dmg_key, sev_key = (damage_type or "").strip(), (severity or "").strip().lower()
    matched_veh = next((k for k in rates if k.lower() == (vehicle_type or "").strip().lower()), None)
    if dmg_key not in dmg_types or matched_veh is None or sev_key not in mults:
        return {"status": "error", "error": "VALIDATION_ERROR", "message": f"Invalid rate card input: {damage_type}, {vehicle_type}, {severity}."}

    entry = dmg_types[dmg_key]
    parts_total = float(sum((entry.get("parts") or {}).values()))
    labour_cost = float(entry.get("labour_hours", 0)) * float(rates[matched_veh])
    multiplier = float(mults[sev_key])
    subtotal = round((parts_total + labour_cost) * multiplier, 2)
    tax = round(subtotal * float(rc.get("tax_rate", 0.0)), 2)

    return {
        "status": "ok",
        "rate_card_id": rc.get("rate_card_id", ""),
        "currency": rc.get("currency", "INR"),
        "damage_type": dmg_key,
        "vehicle_type": matched_veh,
        "severity": sev_key,
        "parts_total": parts_total,
        "labour_cost": labour_cost,
        "severity_multiplier": multiplier,
        "subtotal": subtotal,
        "tax_amount": tax,
        "total_estimate_inr": round(subtotal + tax, 2),
        "note": rc.get("calculation_note", ""),
    }
