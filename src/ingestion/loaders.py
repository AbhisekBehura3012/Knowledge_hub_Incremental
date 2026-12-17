"""PDF document loader."""

from langchain_core.documents import Document
from pypdf import PdfReader

from src.config import settings
from src.ingestion.metadata import load_metadata_map


def load_pdf_documents(rag_dir=None):
    base_dir = rag_dir or settings.RAG_DOCUMENTS_DIR
    if not base_dir.exists():
        return []

    metadata_map = load_metadata_map()
    documents = []
    for pdf_path in sorted(base_dir.rglob("*.pdf")):
        rel = f"rag_documents/{pdf_path.relative_to(base_dir).as_posix()}"
        doc_meta = dict(metadata_map.get(rel, {}))
        # Default missing metadata to restricted so unmapped documents never leak to customers.
        doc_meta.setdefault("access_level", "restricted")
        doc_meta.setdefault("document_id", pdf_path.stem.split("_")[0])
        doc_meta.setdefault("source_type", pdf_path.parent.name)
        doc_meta["source"] = pdf_path.name
        try:
            reader = PdfReader(str(pdf_path))
        except Exception:
            continue
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                documents.append(Document(page_content=text, metadata={**doc_meta, "page": page_num}))
    return documents
