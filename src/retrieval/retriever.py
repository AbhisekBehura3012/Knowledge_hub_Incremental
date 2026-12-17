"""Role-filtered retrieval with source citations."""

from src.config import settings
from src.ingestion.indexer import COLLECTION_NAME
from src.retrieval.dense import dense_search


def retrieve_documents(query, k=4, user_role="customer", persist_directory=None, embedding_function=None, collection_name=COLLECTION_NAME):
    if not isinstance(query, str) or not query.strip():
        return {"status": "error", "error": "INVALID_QUERY", "message": "Query must be a non-empty string.", "results": [], "citations": []}
    if k <= 0:
        return {"status": "error", "error": "INVALID_K", "message": "k must be greater than 0.", "results": [], "citations": []}

    allowed_levels = settings.ALLOWED_ACCESS_LEVELS.get(user_role, ["shared"])
    try:
        store, hits = dense_search(query, k=k, allowed_levels=allowed_levels, persist_directory=persist_directory, embedding_function=embedding_function, collection_name=collection_name)
        if store is None:
            return {"status": "ok", "query": query, "user_role": user_role, "allowed_access_levels": allowed_levels, "results": [], "citations": [], "message": "Vector store is empty; run ingestion first."}
    except Exception as exc:
        return {"status": "error", "error": "RETRIEVAL_ERROR", "message": f"ChromaDB retrieval failed: {exc}", "results": [], "citations": []}

    results, citations = [], []
    for doc, score in hits:
        meta = doc.metadata or {}
        doc_id = meta.get("document_id", "unknown")
        if doc_id != "unknown" and doc_id not in citations:
            citations.append(doc_id)
        results.append({
            "content": doc.page_content,
            "source": meta.get("source", "unknown"),
            "document_id": doc_id,
            "source_type": meta.get("source_type", "unknown"),
            "access_level": meta.get("access_level", "unknown"),
            "page": meta.get("page"),
            "score": round(float(score), 4),
        })

    return {"status": "ok", "query": query, "user_role": user_role, "allowed_access_levels": allowed_levels, "results": results, "citations": citations}
