"""Document ingestion package."""

from src.ingestion.chunking import split_documents
from src.ingestion.indexer import (
    COLLECTION_NAME,
    collection_has_documents,
    get_embeddings,
    get_vector_store,
    ingest_documents,
)
from src.ingestion.loaders import load_pdf_documents
from src.ingestion.metadata import load_metadata_map

__all__ = [
    "COLLECTION_NAME", "get_embeddings", "get_vector_store", "collection_has_documents",
    "load_metadata_map", "load_pdf_documents", "split_documents", "ingest_documents",
]
