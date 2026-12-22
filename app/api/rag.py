import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.models import Document
from app.database.session import get_db
from app.llm.base import LLMClient, LLMError
from app.llm.factory import get_llm
from app.rag.answer import AnswerError, generate_answer
from app.rag.embeddings import Embedder, EmbeddingError, get_embedder
from app.rag.ingest import IngestError, ingest_document
from app.rag.retriever import QueryFilters, Retriever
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
    resume: bool = Field(False, description="Keep existing points and skip chunks already stored (big documents)")

    @model_validator(mode="after")
    def _range_is_ordered(self):
        if self.page_from and self.page_to and self.page_from > self.page_to:
            raise ValueError("page_from must not be greater than page_to")
        return self


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)
    top_k: int | None = Field(None, ge=1, le=20)
    min_score: float | None = Field(None, ge=0.0, le=1.0)
    filters: QueryFilters = QueryFilters()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int | None = Field(None, ge=1, le=20)
    min_score: float | None = Field(None, ge=0.0, le=1.0)
    filters: QueryFilters = QueryFilters()


def _retriever(store: VectorStore, embedder: Embedder) -> Retriever:
    settings = get_settings()
    return Retriever(store, embedder, top_k=settings.retrieval_top_k, min_score=settings.retrieval_min_score,
                     neighbors=settings.retrieval_neighbors)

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
        result = ingest_document(
            doc, embedder, store, page_from=request.page_from, page_to=request.page_to, resume=request.resume
        )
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
        "chunks_skipped": result.chunks_skipped,
        "embedding_model": result.embedding_model,
    }


@router.post("/search")
def search(
    request: SearchRequest,
    store: VectorStore = Depends(get_store),
    embedder: Embedder = Depends(get_embedder_dependency),
):
    """Find the chunks most similar to the question. No LLM involved; returns the raw evidence."""
    try:
        chunks = _retriever(store, embedder).retrieve(
            request.query, filters=request.filters, top_k=request.top_k, min_score=request.min_score
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except EmbeddingError as exc:
        logger.warning("Embedding failed for a search: %s", exc)
        raise HTTPException(502, str(exc))
    except VectorStoreError as exc:
        raise HTTPException(503, str(exc))
    return {"query": request.query, "count": len(chunks), "results": [c.to_dict() for c in chunks]}


@router.post("/query")
def query(
    request: QueryRequest,
    store: VectorStore = Depends(get_store),
    embedder: Embedder = Depends(get_embedder_dependency),
    llm: LLMClient = Depends(get_llm),
):
    """Answer a question from the indexed documents, with citations. "Not found" if they do not say."""
    try:
        chunks = _retriever(store, embedder).retrieve(
            request.question, filters=request.filters, top_k=request.top_k, min_score=request.min_score
        )
        answer = generate_answer(request.question, chunks, llm)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except EmbeddingError as exc:
        logger.warning("Embedding failed for a question: %s", exc)
        raise HTTPException(502, str(exc))
    except VectorStoreError as exc:
        raise HTTPException(503, str(exc))
    except LLMError as exc:
        logger.warning("LLM call failed: %s", exc)
        raise HTTPException(502, "The language model call failed")
    except AnswerError as exc:
        logger.warning("Unusable model reply: %s", exc)
        raise HTTPException(502, str(exc))
    return {"question": request.question, **answer.to_dict()}


@router.delete("/documents/{document_id}")
def delete_from_index(document_id: uuid.UUID, store: VectorStore = Depends(get_store)):
    """Remove a document's chunks from the vector database. The document record stays in PostgreSQL."""
    try:
        return {"document_id": str(document_id), "deleted_points": store.delete_document(str(document_id))}
    except VectorStoreError as exc:
        raise HTTPException(503, str(exc))