"""Qdrant access: one collection holding one point per chunk (vector + metadata payload)."""
import logging
from dataclasses import dataclass
from functools import lru_cache

from qdrant_client import QdrantClient, models

from app.core.config import get_settings

logger = logging.getLogger(__name__)

# Metadata fields that search can filter on (exact match).
FILTER_FIELDS = (
    "document_id",
    "document_type",
    "oem",
    "product_name",
    "product_version",
    "operating_system",
    "document_version",
)


# Payload field on every point naming the embedder that made its vector (see Embedder.profile).
PROFILE_FIELD = "embedding_profile"


class VectorStoreError(Exception):
    """The vector database failed or is not reachable."""


@dataclass
class Point:
    id: str
    vector: list[float]
    payload: dict


@dataclass
class SearchHit:
    score: float
    payload: dict


def _equals(field: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=field, match=models.MatchValue(value=value))


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str):
        self._client = client
        self.collection = collection

    def _run(self, action, *args, **kwargs):
        try:
            return action(*args, **kwargs)
        except VectorStoreError:
            raise
        except Exception as exc:
            logger.warning("Vector database call failed: %s", type(exc).__name__)
            raise VectorStoreError(f"Vector database error ({type(exc).__name__})") from exc

    def health(self) -> dict:
        exists = self._run(self._client.collection_exists, self.collection)
        info = {
            "collection": self.collection,
            "collection_exists": exists,
            "points": 0,
            "vector_size": None,
            "embedding_profile": None,
        }
        if exists:
            info["points"] = self._run(self._client.count, self.collection, exact=True).count
            info["vector_size"] = self._vector_size()
            info["embedding_profile"] = self._stored_profile()
        return info

    def _stored_profile(self) -> str | None:
        """Embedding profile of the stored vectors; None if the collection is empty or predates profile tracking."""
        found, _ = self._run(self._client.scroll, self.collection, limit=1, with_payload=[PROFILE_FIELD], with_vectors=False)
        return (found[0].payload or {}).get(PROFILE_FIELD) if found else None

    def assert_compatible(self, profile: str) -> None:
        """Raise unless this collection is empty/missing or was built with exactly this embedding profile.

        Two models with the same vector size still live in different vector spaces, so size alone proves nothing.
        """
        if not self._run(self._client.collection_exists, self.collection):
            return
        found, _ = self._run(self._client.scroll, self.collection, limit=1, with_payload=[PROFILE_FIELD], with_vectors=False)
        if not found:
            return
        stored = (found[0].payload or {}).get(PROFILE_FIELD)
        if stored == profile:
            return
        was = f"was built with '{stored}'" if stored else "holds vectors with no recorded embedding model (for example Gemini embeddings from before profile tracking)"
        raise VectorStoreError(
            f"Collection '{self.collection}' {was}, but the active embedder is '{profile}'. "
            "These vectors cannot be mixed. Set QDRANT_COLLECTION to a new name and index the documents again; "
            "the existing collection is left untouched."
        )

    def _vector_size(self) -> int:
        details = self._run(self._client.get_collection, self.collection)
        return details.config.params.vectors.size

    def ensure_collection(self, dimension: int, profile: str | None = None) -> None:
        """Create the collection if needed. Refuse if it holds vectors of a different size or embedding profile."""
        if self._run(self._client.collection_exists, self.collection):
            existing = self._vector_size()
            if existing != dimension:
                raise VectorStoreError(
                    f"Collection '{self.collection}' stores vectors of size {existing} but the embedder "
                    f"produces size {dimension}. Use a new collection name and index again."
                )
            if profile:
                self.assert_compatible(profile)
            return
        self._run(
            self._client.create_collection,
            self.collection,
            vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
        )
        for field in FILTER_FIELDS:  # faster filtering on a server; ignored in local mode
            self._run(
                self._client.create_payload_index,
                self.collection,
                field_name=field,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )

    def upsert(self, points: list[Point]) -> None:
        """Insert points, or overwrite those with the same id (so re-indexing never duplicates)."""
        if not points:
            return
        structs = [models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points]
        self._run(self._client.upsert, self.collection, points=structs)

    def existing_ids(self, ids: list[str]) -> set[str]:
        """Which of these point ids are already stored. Lets a big index run resume where it stopped."""
        if not ids or not self._run(self._client.collection_exists, self.collection):
            return set()
        records = self._run(self._client.retrieve, self.collection, ids=ids, with_payload=False, with_vectors=False)
        return {str(r.id) for r in records}

    def delete_document(self, document_id: str) -> int:
        """Remove every chunk of one document. Returns how many were removed."""
        if not self._run(self._client.collection_exists, self.collection):
            return 0
        condition = models.Filter(must=[_equals("document_id", document_id)])
        count = self._run(self._client.count, self.collection, count_filter=condition, exact=True).count
        if count:
            self._run(self._client.delete, self.collection, points_selector=models.FilterSelector(filter=condition))
        return count

    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        filters: dict[str, str] | None = None,
        min_score: float | None = None,
    ) -> list[SearchHit]:
        conditions = []
        for field, value in (filters or {}).items():
            if field not in FILTER_FIELDS:
                raise ValueError(f"Cannot filter on '{field}'")
            if value:
                conditions.append(_equals(field, value))
        if not self._run(self._client.collection_exists, self.collection):
            return []
        response = self._run(
            self._client.query_points,
            self.collection,
            query=vector,
            query_filter=models.Filter(must=conditions) if conditions else None,
            limit=top_k,
            score_threshold=min_score,
            with_payload=True,
        )
        return [SearchHit(score=p.score, payload=p.payload or {}) for p in response.points]


@lru_cache
def _client() -> QdrantClient:
    s = get_settings()
    if s.qdrant_path:
        return QdrantClient(path=s.qdrant_path)
    return QdrantClient(url=s.qdrant_url, timeout=30)


def get_store() -> VectorStore:
    return VectorStore(_client(), get_settings().qdrant_collection)