"""Long-term customer preference memory using LangGraph Store."""

from langgraph.store.memory import InMemoryStore

# Only non-sensitive preferences may be stored across threads.
ALLOWED_PREFERENCE_KEYS = {"preferred_contact", "preferred_language", "communication_tone"}


def create_memory_store():
    return InMemoryStore()


def _namespace(customer_id):
    return ("customers", customer_id.strip(), "preferences")


def save_customer_preference(store, customer_id, key, value):
    if store is None:
        return {"status": "error", "error": "NO_STORE", "message": "Memory store is not configured."}
    if not isinstance(customer_id, str) or not customer_id.strip():
        return {"status": "error", "error": "INVALID_CUSTOMER_ID", "message": "Customer ID is required."}

    norm_key = (key or "").strip().lower()
    if norm_key not in ALLOWED_PREFERENCE_KEYS:
        return {"status": "error", "error": "DISALLOWED_PREFERENCE_KEY", "message": f"Key '{key}' is not allowed."}

    clean_val = str(value).strip()
    store.put(_namespace(customer_id), norm_key, {"value": clean_val})
    return {"status": "ok", "customer_id": customer_id.strip(), "key": norm_key, "value": clean_val}


def get_customer_preferences(store, customer_id):
    if store is None or not isinstance(customer_id, str) or not customer_id.strip():
        return {}
    return {
        item.key: str(item.value.get("value", ""))
        for item in store.search(_namespace(customer_id))
        if isinstance(item.value, dict) and "value" in item.value
    }
