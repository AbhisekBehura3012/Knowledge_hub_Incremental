"""Claims dataset endpoints."""

import json

from fastapi import APIRouter, Depends, HTTPException, status

from src.backend.deps import get_current_user
from src.backend.schemas import UserInfo
from src.config import settings
from src.tools.guardrails import validate_claim_id

router = APIRouter(prefix="/api/claims", tags=["claims"])


def _load_claims() -> list[dict]:
    if not settings.CLAIMS_PATH.exists():
        return []
    try:
        return json.loads(settings.CLAIMS_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


@router.get("")
def list_claims(current_user: UserInfo = Depends(get_current_user)):
    claims = _load_claims()
    if current_user.role == "customer" and current_user.customer_id:
        claims = [c for c in claims if c.get("customer_id") == current_user.customer_id]
    return {"claims": claims, "count": len(claims)}


@router.get("/{claim_id}")
def get_claim(claim_id: str, current_user: UserInfo = Depends(get_current_user)):
    check = validate_claim_id(claim_id)
    if not check["valid"]:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=check["message"])

    normalized = check["claim_id"]
    claim = next((c for c in _load_claims() if c.get("claim_id") == normalized), None)
    if not claim:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Claim '{normalized}' not found.")

    if current_user.role == "customer" and current_user.customer_id and claim.get("customer_id") != current_user.customer_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="You can only view your own claims.")
    return claim
