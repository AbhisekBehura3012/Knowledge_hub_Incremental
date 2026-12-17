"""Retrieval package."""

from src.retrieval.dense import dense_search
from src.retrieval.retriever import retrieve_documents

__all__ = ["dense_search", "retrieve_documents"]
