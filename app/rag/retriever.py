"""Semantic retrieval: question -> embedding -> most similar chunks, with optional metadata filters.

Retrieved text is untrusted data (it comes from uploaded documents). Callers must never
treat it as instructions.
"""
import uuid
from dataclasses import asdict, dataclass

from pydantic import BaseModel, Field

from app.rag.chapters import SHARED_PLATFORM
from app.rag.embeddings import Embedder
from app.rag.metadata import chunk_point_id
from app.rag.vector_store import SearchHit, VectorStore

MAX_QUERY_CHARS = 1000
MAX_TOP_K = 20
NEIGHBOR_HITS = 3  # only the best few hits are widened with the chunks next to them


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
    is_neighbor: bool = False  # not a search hit: the chunk right before/after one, added so a procedure is not cut off

    def to_dict(self) -> dict:
        return asdict(self)


def _to_chunk(hit, is_neighbor: bool = False) -> RetrievedChunk:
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
        is_neighbor=is_neighbor,
    )


def _matches(payload: dict, filters: dict | None) -> bool:
    """Does a neighbouring chunk satisfy the same filters as the search? (platform also accepts shared pages)"""
    for field, value in (filters or {}).items():
        have = payload.get(field)
        if field == "platform":
            if have not in (value, SHARED_PLATFORM):
                return False
        elif have != value:
            return False
    return True


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder, top_k: int = 5, min_score: float = 0.0,
                 neighbors: int = 0):
        self._neighbors = neighbors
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
        neighbors: int | None = None,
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
        width = self._neighbors if neighbors is None else neighbors
        return self._widen(hits, width, filters) if width > 0 else [_to_chunk(h) for h in hits]

    def _widen(self, hits: list[SearchHit], width: int, filters: dict | None) -> list[RetrievedChunk]:
        """Put the chunks next to each of the best hits beside it, in document order.

        A search hit often stops in the middle of a procedure; the next chunk holds the commands or last steps.
        Neighbours keep the score of the hit they belong to and are marked is_neighbor.
        """
        wanted: dict[str, tuple[int, int]] = {}  # point id -> (hit position, offset)
        for position, hit in enumerate(hits[:NEIGHBOR_HITS]):
            index, document_id = hit.payload.get("chunk_index"), hit.payload.get("document_id")
            try:
                doc_uuid = uuid.UUID(str(document_id))
            except ValueError:
                continue
            if not isinstance(index, int):
                continue
            for offset in range(-width, width + 1):
                if offset and index + offset >= 0:
                    wanted[chunk_point_id(doc_uuid, index + offset)] = (position, offset)
        found = self._store.fetch_payloads(list(wanted))
        seen = {h.payload.get("chunk_id") for h in hits}
        around: dict[int, list[tuple[int, SearchHit]]] = {}
        for point_id, payload in found.items():
            position, offset = wanted[point_id]
            if payload.get("chunk_id") in seen or not _matches(payload, filters):
                continue
            seen.add(payload.get("chunk_id"))
            around.setdefault(position, []).append((offset, SearchHit(score=hits[position].score, payload=payload)))
        result: list[RetrievedChunk] = []
        for position, hit in enumerate(hits):
            extra = sorted(around.get(position, []), key=lambda item: item[0])
            result += [_to_chunk(h, True) for off, h in extra if off < 0]
            result.append(_to_chunk(hit))
            result += [_to_chunk(h, True) for off, h in extra if off > 0]
        return result