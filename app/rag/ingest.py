"""Index one stored document: pages -> chunks -> embeddings -> Qdrant."""
import logging
from dataclasses import dataclass
from pathlib import Path

from app.database.models import Document
from app.ingestion.chunking import chunk_pages
from app.ingestion.pages import extract_pages
from app.rag.embeddings import Embedder
from app.rag.metadata import build_chunk_metadata, chunk_point_id
from app.rag.vector_store import Point, VectorStore

logger = logging.getLogger(__name__)

INDEX_BATCH = 64  # chunks embedded and stored per round, so memory stays small


class IngestError(Exception):
    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


@dataclass
class IngestResult:
    document_id: str
    chunks_indexed: int
    embedding_model: str


def ingest_document(
    doc: Document,
    embedder: Embedder,
    store: VectorStore,
    page_from: int | None = None,
    page_to: int | None = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> IngestResult:
    if doc.kind not in ("pdf", "docx"):
        raise IngestError("Only PDF and DOCX documents can be indexed")
    if doc.needs_ocr:
        raise IngestError("This PDF looks scanned; it needs OCR before it can be indexed")
    path = Path(doc.stored_path)
    if not path.exists():
        raise IngestError("The stored file is missing", status=410)

    chunks = chunk_pages(extract_pages(path), chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if page_from is not None or page_to is not None:
        chunks = [
            c
            for c in chunks
            if c.page is not None
            and (page_from is None or c.page >= page_from)
            and (page_to is None or c.page <= page_to)
        ]
    if not chunks:
        raise IngestError("No text to index (check the page range)")

    first = True
    for start in range(0, len(chunks), INDEX_BATCH):
        batch = chunks[start : start + INDEX_BATCH]
        vectors = embedder.embed_documents([c.text for c in batch])
        if first:
            # Only now do we know the vector size. Replace the document's old points
            # after the first successful embedding, so a failure leaves them untouched.
            store.ensure_collection(len(vectors[0]))
            store.delete_document(str(doc.id))
            first = False
        store.upsert(
            [
                Point(
                    id=chunk_point_id(doc.id, c.index),
                    vector=vector,
                    payload={**build_chunk_metadata(doc, c), "text": c.text, "embedding_model": embedder.model_name},
                )
                for c, vector in zip(batch, vectors)
            ]
        )
    logger.info("Indexed %s chunks of document %s", len(chunks), doc.id)
    return IngestResult(document_id=str(doc.id), chunks_indexed=len(chunks), embedding_model=embedder.model_name)