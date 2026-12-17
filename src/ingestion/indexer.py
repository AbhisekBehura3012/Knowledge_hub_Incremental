"""ChromaDB vector store setup and PDF indexing."""

import os
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.config import settings
from src.ingestion.chunking import split_documents
from src.ingestion.loaders import load_pdf_documents

COLLECTION_NAME = "knowledgehub_motor_claims"
DEFAULT_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001").strip()


def get_embeddings():
    settings.validate_api_key()
    return GoogleGenerativeAIEmbeddings(model=DEFAULT_EMBEDDING_MODEL, google_api_key=settings.GOOGLE_API_KEY)


def get_vector_store(persist_directory=None, embedding_function=None, collection_name=COLLECTION_NAME):
    target = persist_directory or settings.CHROMA_DB_DIR
    target.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=collection_name,
        persist_directory=str(target),
        embedding_function=embedding_function or get_embeddings(),
    )


def collection_has_documents(vector_store):
    try:
        return vector_store._collection.count() > 0
    except Exception:
        return False


def ingest_documents(force_rebuild=False, persist_directory=None, embedding_function=None, collection_name=COLLECTION_NAME):
    if not settings.RAG_DOCUMENTS_DIR.exists():
        return {"status": "error", "error": "RAG_DIR_NOT_FOUND", "message": f"RAG directory not found: {settings.RAG_DOCUMENTS_DIR}"}
    try:
        store = get_vector_store(persist_directory=persist_directory, embedding_function=embedding_function, collection_name=collection_name)
    except Exception as exc:
        return {"status": "error", "error": "VECTOR_STORE_ERROR", "message": f"Failed to initialize ChromaDB/embeddings: {exc}"}

    if not force_rebuild and collection_has_documents(store):
        return {"status": "skipped", "reason": "Collection already populated.", "chunks_indexed": store._collection.count(), "collection_name": collection_name}

    pages = load_pdf_documents()
    if not pages:
        return {"status": "error", "error": "NO_PDF_DOCUMENTS", "message": f"No readable PDF pages found in {settings.RAG_DOCUMENTS_DIR}."}

    chunks = split_documents(pages)
    try:
        if force_rebuild and collection_has_documents(store):
            ids = store._collection.get().get("ids", [])
            if ids:
                store._collection.delete(ids=ids)
        store.add_documents(chunks)
    except Exception as exc:
        return {"status": "error", "error": "INGESTION_FAILED", "message": f"Failed to embed/store chunks: {exc}"}

    return {"status": "ok", "pages_loaded": len(pages), "chunks_indexed": len(chunks), "collection_name": collection_name}
