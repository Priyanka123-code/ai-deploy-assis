"""Index one stored document: pages -> chunks -> embeddings -> Qdrant."""
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.database.models import Document
from app.ingestion.chunking import chunk_pages
from app.ingestion.pages import extract_pages
from app.rag.embeddings import Embedder
from app.rag.metadata import build_chunk_metadata, chunk_point_id
from app.rag.vector_store import Point, VectorStore

logger = logging.getLogger(__name__)

INDEX_BATCH = 64  # chunks embedded and stored per round, so memory stays small

# progress(chunks_done, chunks_total, chunks_skipped)
Progress = Callable[[int, int, int], None]


class IngestError(Exception):
    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


@dataclass
class IngestResult:
    document_id: str
    chunks_indexed: int
    embedding_model: str
    chunks_skipped: int = 0


def ingest_document(
    doc: Document,
    embedder: Embedder,
    store: VectorStore,
    page_from: int | None = None,
    page_to: int | None = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    resume: bool = False,
    batch_size: int = INDEX_BATCH,
    pause: float = 0.0,
    progress: Progress | None = None,
) -> IngestResult:
    """Index a document.

    resume=False (default): the document's old points are replaced once the first batch
    has been embedded successfully, so a failure leaves them untouched.
    resume=True: nothing is deleted; chunks that are already stored are skipped. Use it for
    big documents: run again after a failure and it continues where it stopped, and page
    ranges add up instead of replacing each other. Chunk ids are stable, so this is safe.
    """
    if doc.kind not in ("pdf", "docx"):
        raise IngestError("Only PDF and DOCX documents can be indexed")
    if doc.needs_ocr:
        raise IngestError("This PDF looks scanned; it needs OCR before it can be indexed")
    path = Path(doc.stored_path)
    if not path.exists():
        raise IngestError("The stored file is missing", status=410)
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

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

    total, skipped, done = len(chunks), 0, 0
    replace_pending = not resume
    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        ids = {c.index: chunk_point_id(doc.id, c.index) for c in batch}
        if resume:
            already = store.existing_ids(list(ids.values()))
            todo = [c for c in batch if ids[c.index] not in already]
            skipped += len(batch) - len(todo)
        else:
            todo = batch
        if todo:
            vectors = embedder.embed_documents([c.text for c in todo])
            store.ensure_collection(len(vectors[0]))
            if replace_pending:
                store.delete_document(str(doc.id))
                replace_pending = False
            store.upsert(
                [
                    Point(
                        id=ids[c.index],
                        vector=vector,
                        payload={**build_chunk_metadata(doc, c), "text": c.text, "embedding_model": embedder.model_name},
                    )
                    for c, vector in zip(todo, vectors)
                ]
            )
            if pause:
                time.sleep(pause)
        done += len(batch)
        if progress:
            progress(done, total, skipped)
    logger.info("Indexed %s chunks of document %s (%s already present)", total - skipped, doc.id, skipped)
    return IngestResult(
        document_id=str(doc.id),
        chunks_indexed=total - skipped,
        embedding_model=embedder.model_name,
        chunks_skipped=skipped,
    )