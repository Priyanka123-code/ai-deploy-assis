"""Index one stored document: pages -> chunks -> embeddings -> Qdrant."""
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.database.models import Document
from app.ingestion import chunking, pages
from app.ingestion.chunking import Chunk, chunk_pages
from app.ingestion.pages import extract_pages
from app.rag.embeddings import Embedder
from app.rag.metadata import build_chunk_metadata, chunk_point_id
from app.rag.vector_store import PROFILE_FIELD, Point, VectorStore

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


def _chunks_for(path: Path, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Chunks of the whole document, cached next to the stored file.

    Reading an 11,000-page PDF takes minutes. The first run does it once and saves the chunks;
    later runs (resume, another page range) load the saved chunks. The cache is ignored, and
    rebuilt, if the file, the chunk settings or the extraction/chunking code changed, so chunk
    numbers (and therefore point ids) never silently shift.
    """
    stat = path.stat()
    code = hashlib.sha256(Path(pages.__file__).read_bytes() + Path(chunking.__file__).read_bytes()).hexdigest()
    key = {"size": stat.st_size, "mtime": stat.st_mtime_ns, "chunk_size": chunk_size, "chunk_overlap": chunk_overlap, "code": code}
    cache = path.with_name(f"{path.name}.chunks.json")
    try:
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved.get("key") == key:
            return [Chunk(index=i, text=t, page=p, section=sec) for i, t, p, sec in saved["chunks"]]
    except (OSError, ValueError, KeyError, TypeError):
        pass  # no cache, or an unreadable one: rebuild
    chunks = chunk_pages(extract_pages(path), chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    try:
        tmp = cache.with_name(cache.name + ".tmp")
        tmp.write_text(json.dumps({"key": key, "chunks": [[c.index, c.text, c.page, c.section] for c in chunks]}), encoding="utf-8")
        os.replace(tmp, cache)
    except OSError:
        logger.warning("Could not save the chunk cache for %s", path.name)  # slower restarts, but still correct
    return chunks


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
    profile = getattr(embedder, "profile", None)
    if profile:
        store.assert_compatible(profile)  # fail now, before reading the PDF or calling the embedder

    chunks = _chunks_for(path, chunk_size, chunk_overlap)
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
            store.ensure_collection(len(vectors[0]), profile)
            if replace_pending:
                store.delete_document(str(doc.id))
                replace_pending = False
            store.upsert(
                [
                    Point(
                        id=ids[c.index],
                        vector=vector,
                        payload={
                            **build_chunk_metadata(doc, c),
                            "text": c.text,
                            "embedding_model": embedder.model_name,
                            PROFILE_FIELD: profile,
                        },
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