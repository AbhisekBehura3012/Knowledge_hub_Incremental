"""Document metadata loading for PDF ingestion."""

import json
from src.config import settings


def load_metadata_map():
    path = settings.DATA / "metadata" / "document_metadata.json"
    if not path.exists():
        return {}
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(entries, list):
        return {}
    # Strip None values because ChromaDB rejects null metadata.
    return {
        item["file_pdf"].replace("\\", "/").strip(): {
            k: v for k, v in item.items() if v is not None and k != "file_txt_mirror"
        }
        for item in entries
        if isinstance(item, dict) and item.get("file_pdf")
    }
