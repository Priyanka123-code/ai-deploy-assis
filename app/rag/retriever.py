"""Semantic retrieval: question -> embedding -> most similar chunks, with optional metadata filters.

Retrieved text is untrusted data (it comes from uploaded documents). Callers must never
treat it as instructions.
"""
from dataclasses import asdict, dataclass

from pydantic import BaseModel, Field

from app.rag.embeddings import Embedder
from app.rag.vector_store import VectorStore

MAX_QUERY_CHARS = 1000
MAX_TOP_K = 20


class QueryFilters(BaseModel):
    """Only chunks whose metadata matches exactly are searched. Empty fields are ignored.

    Chunks whose metadata is unknown (NULL) never match a filter on that field.
    """

    document_id: str | None = Field(None, description="Search inside one document")
    document_type: str | None = None
    oem: str | None = None
    product_name: str | None = None
    product_version: str | None = None
    operating_system: str | None = None
    document_version: str | None = None
    platform: str | None = Field(
        None, description="Platform inside a large guide, e.g. 'VMware vSphere'. Pages that apply to every platform are included."
    )

    def as_dict(self) -> dict[str, str]:
        return {k: v.strip() for k, v in self.model_dump().items() if v and v.strip()}


@dataclass
class RetrievedChunk:
    score: float
    text: str
    source_reference: str
    document_id: str | None
    document_name: str | None
    page_number: int | None
    section_heading: str | None
    oem: str | None
    product_name: str | None
    product_version: str | None
    operating_system: str | None
    document_version: str | None
    chunk_id: str | None

    def to_dict(self) -> dict:
        return asdict(self)


def _to_chunk(hit) -> RetrievedChunk:
    p = hit.payload
    return RetrievedChunk(
        score=round(float(hit.score), 4),
        text=p.get("text", ""),
        source_reference=p.get("source_reference", ""),
        document_id=p.get("document_id"),
        document_name=p.get("document_name"),
        page_number=p.get("page_number"),
        section_heading=p.get("section_heading"),
        oem=p.get("oem"),
        product_name=p.get("product_name"),
        product_version=p.get("product_version"),
        operating_system=p.get("operating_system"),
        document_version=p.get("document_version"),
        chunk_id=p.get("chunk_id"),
    )


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder, top_k: int = 5, min_score: float = 0.0):
        self._store = store
        self._embedder = embedder
        self._top_k = top_k
        self._min_score = min_score

    def retrieve(
        self,
        question: str,
        filters: QueryFilters | dict | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Best chunks first. An empty list means nothing relevant was found."""
        question = (question or "").strip()
        if not question:
            raise ValueError("The question is empty")
        if len(question) > MAX_QUERY_CHARS:
            raise ValueError(f"The question is longer than {MAX_QUERY_CHARS} characters")
        k = self._top_k if top_k is None else top_k
        if not 1 <= k <= MAX_TOP_K:
            raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}")
        threshold = self._min_score if min_score is None else min_score
        if isinstance(filters, QueryFilters):
            filters = filters.as_dict()

        profile = getattr(self._embedder, "profile", None)
        if profile:
            self._store.assert_compatible(profile)  # refuse vectors from a different embedding model
        vector = self._embedder.embed_query(question)
        hits = self._store.search(
            vector,
            top_k=k,
            filters=filters or None,
            min_score=threshold if threshold > 0 else None,
        )
        return [_to_chunk(h) for h in hits]