import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.orm import Session

from app.database.models import Document
from app.database.session import get_db
from app.rag.embeddings import Embedder, EmbeddingError, get_embedder
from app.rag.ingest import IngestError, ingest_document
from app.rag.vector_store import VectorStore, VectorStoreError, get_store

router = APIRouter(prefix="/rag", tags=["rag"])
logger = logging.getLogger(__name__)


def get_embedder_dependency() -> Embedder:
    try:
        return get_embedder()
    except EmbeddingError as exc:
        raise HTTPException(503, str(exc))


class IngestRequest(BaseModel):
    document_id: uuid.UUID
    page_from: int | None = Field(None, ge=1)
    page_to: int | None = Field(None, ge=1)

    @model_validator(mode="after")
    def _range_is_ordered(self):
        if self.page_from and self.page_to and self.page_from > self.page_to:
            raise ValueError("page_from must not be greater than page_to")
        return self


@router.get("/health")
def rag_health(store: VectorStore = Depends(get_store)):
    try:
        return {"status": "ok", **store.health()}
    except VectorStoreError as exc:
        logger.warning("RAG health check failed: %s", exc)
        raise HTTPException(503, "Vector database is not reachable")


@router.post("/ingest")
def ingest(
    request: IngestRequest,
    db: Session = Depends(get_db),
    store: VectorStore = Depends(get_store),
    embedder: Embedder = Depends(get_embedder_dependency),
):
    doc = db.get(Document, request.document_id)
    if doc is None:
        raise HTTPException(404, "Document not found")
    try:
        result = ingest_document(doc, embedder, store, page_from=request.page_from, page_to=request.page_to)
    except IngestError as exc:
        raise HTTPException(exc.status, str(exc))
    except EmbeddingError as exc:
        logger.warning("Embedding failed for %s: %s", doc.id, exc)
        raise HTTPException(502, str(exc))
    except VectorStoreError as exc:
        raise HTTPException(503, str(exc))
    return {
        "document_id": result.document_id,
        "chunks_indexed": result.chunks_indexed,
        "embedding_model": result.embedding_model,
    }


@router.delete("/documents/{document_id}")
def delete_from_index(document_id: uuid.UUID, store: VectorStore = Depends(get_store)):
    """Remove a document's chunks from the vector database. The document record stays in PostgreSQL."""
    try:
        return {"document_id": str(document_id), "deleted_points": store.delete_document(str(document_id))}
    except VectorStoreError as exc:
        raise HTTPException(503, str(exc))