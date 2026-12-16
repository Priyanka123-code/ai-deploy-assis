"""Turn text into embeddings (lists of numbers that capture meaning).

GeminiEmbedder calls Google's embeddings API (same key as the Gemini LLM).
HashingEmbedder is an offline stand-in for tests and development without a key;
it only knows about shared words.
"""
import hashlib
import logging
import math
import re
import time
from typing import Callable, Protocol

from app.core.config import get_settings

logger = logging.getLogger(__name__)

RETRY_STATUSES = {429, 500, 502, 503, 504}


class EmbeddingError(Exception):
    """Embedding failed. Messages never contain the API key or the text sent."""


class Embedder(Protocol):
    model_name: str
    dimension: int | None

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """1.0 means the same direction (very similar meaning); near 0 means unrelated."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class GeminiEmbedder:
    """Gemini embeddings through the google-genai SDK (model gemini-embedding-001).

    Documents and questions use different task types, which improves retrieval. Vectors
    smaller than the default 3072 are not normalized by Google, so we normalize them here.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dimension: int = 768,
        batch_size: int = 16,
        max_retries: int = 5,
        client=None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not api_key and client is None:
            raise EmbeddingError("LLM_API_KEY is not set (Gemini embeddings use the Gemini key)")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if not 128 <= dimension <= 3072:
            raise ValueError("dimension must be between 128 and 3072")
        if client is None:
            from google import genai

            client = genai.Client(api_key=api_key)
        self.model_name = model
        self.dimension = dimension
        self._client = client
        self._batch_size = batch_size
        self._max_retries = max_retries
        self._sleep = sleep

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if any(not t.strip() for t in texts):
            raise ValueError("cannot embed blank text")
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self._batch_size], "RETRIEVAL_DOCUMENT"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("cannot embed blank text")
        return self._embed_batch([text], "RETRIEVAL_QUERY")[0]

    def _embed_batch(self, batch: list[str], task_type: str) -> list[list[float]]:
        from google.genai import types

        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dimension)
        code = None
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.models.embed_content(model=self.model_name, contents=batch, config=config)
                return self._parse(response, len(batch))
            except EmbeddingError:
                raise
            except Exception as exc:  # SDK raises many types; never include its message (it may echo input)
                code = getattr(exc, "code", None)
                if code not in RETRY_STATUSES:
                    hint = " (check LLM_API_KEY)" if code in (401, 403) else ""
                    where = f"HTTP {code}" if code else type(exc).__name__
                    raise EmbeddingError(f"Gemini embedding failed: {where}{hint}") from exc
                if attempt < self._max_retries:
                    # 429 = per-minute quota: short waits are useless, wait for the minute to roll over
                    delay = float(min(20 * (attempt + 1), 65)) if code == 429 else float(min(2**attempt, 30))
                    logger.warning("Gemini embeddings returned %s; retrying in %.0fs", code, delay)
                    self._sleep(delay)
        raise EmbeddingError(f"Gemini embeddings still failing after {self._max_retries + 1} attempts (HTTP {code})")

    def _parse(self, response, expected: int) -> list[list[float]]:
        items = getattr(response, "embeddings", None) or []
        if len(items) != expected:
            raise EmbeddingError("Embedding API returned the wrong number of vectors")
        vectors = []
        for item in items:
            values = [float(x) for x in (item.values or [])]
            if len(values) != self.dimension:
                raise EmbeddingError("Embedding API returned a vector of an unexpected size")
            norm = math.sqrt(sum(x * x for x in values))
            if not norm:
                raise EmbeddingError("Embedding API returned an empty vector")
            vectors.append([x / norm for x in values])
        return vectors


class HashingEmbedder:
    """Offline stand-in: words are hashed into a fixed-size vector. For tests and development only."""

    model_name = "hashing-offline"

    def __init__(self, dimension: int = 64):
        self.dimension = dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if any(not t.strip() for t in texts):
            raise ValueError("cannot embed blank text")
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vec[int(hashlib.sha256(word.encode()).hexdigest(), 16) % self.dimension] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec] if norm else vec


def get_embedder() -> Embedder:
    s = get_settings()
    if s.embedding_provider == "gemini":
        return GeminiEmbedder(
            api_key=s.llm_api_key.get_secret_value(),
            model=s.embedding_model,
            dimension=s.embedding_dimension,
            batch_size=s.embedding_batch_size,
        )
    if s.embedding_provider == "hashing":
        return HashingEmbedder()
    raise EmbeddingError(f"Unsupported embedding provider: {s.embedding_provider}")