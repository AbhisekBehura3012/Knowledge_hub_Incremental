import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
AUTH_SECRET_KEY = os.getenv("AUTH_SECRET_KEY", "")
KNOWLEDGEHUB_API_URL = os.getenv("KNOWLEDGEHUB_API_URL", "http://127.0.0.1:8000")

DATA = ROOT / "data"
CLAIMS_PATH = DATA / "structured_data" / "claims.json"
POLICIES_PATH = DATA / "structured_data" / "policies.json"
COVERAGE_RULES_PATH = DATA / "structured_data" / "coverage_rules.json"
RATE_CARD_PATH = DATA / "structured_data" / "rate_card.json"
RAG_DOCUMENTS_DIR = DATA / "rag_documents"

CHROMA_DB_DIR = ROOT / "storage" / "chroma_db"
CHECKPOINTS_DB_PATH = ROOT / "storage" / "checkpoints.db"
CLAIMS_DB_PATH = ROOT / "storage" / "claims.db"

MAX_SUPERVISOR_STEPS = 5

ALLOWED_ACCESS_LEVELS = {
    "customer": ["shared"],
    "claim_officer": ["shared", "claims_reviewer"],
}


def validate_api_key():
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing in .env")
