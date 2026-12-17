"""Dense vector similarity search over ChromaDB."""

from src.ingestion.indexer import COLLECTION_NAME, collection_has_documents, get_vector_store


def dense_search(query, k=4, allowed_levels=None, persist_directory=None, embedding_function=None, collection_name=COLLECTION_NAME):
    store = get_vector_store(persist_directory=persist_directory, embedding_function=embedding_function, collection_name=collection_name)
    if not collection_has_documents(store):
        return None, []
    chroma_filter = {"access_level": {"$in": allowed_levels}} if allowed_levels else None
    hits = store.similarity_search_with_relevance_scores(query=query, k=k, filter=chroma_filter)
    return store, hits
