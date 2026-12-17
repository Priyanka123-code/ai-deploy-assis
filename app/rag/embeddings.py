"""Turn text into embeddings (lists of numbers that capture meaning).

OllamaEmbedder calls an Ollama server (local, or another machine) with the nomic-embed-text model.
HashingEmbedder is an offline stand-in for tests; it only knows about shared words.

Every embedder has a `profile`: a short string naming provider, model, vector size and text
preprocessing. Vectors are only comparable when the profile is identical, so the vector store
records it and refuses to mix profiles (see vector_store.py).
"""
import hashlib
import logging
import math
import re
import time
from typing import Callable, Protocol
from urllib.parse import urlparse

import httpx2

from app.core.config import get_settings

logger = logging.getLogger(__name__)

RETRY_STATUSES = {408, 429, 500, 502, 503, 504}

# nomic-embed-text must be told what a text is for. Documents and questions use different prefixes.
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
NOMIC_PREPROCESSING = "nomic-prefixes-v1"  # bump if the prefixes above ever change


class EmbeddingError(Exception):
    """Embedding failed. Messages never contain keys or the text sent."""


class Embedder(Protocol):
    model_name: str
    dimension: int | None
    profile: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """1.0 means the same direction (very similar meaning); near 0 means unrelated."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class OllamaEmbedder:
    """Embeddings from Ollama's /api/embed endpoint (default model: nomic-embed-text).

    Chunks are sent as "search_document: <text>" and questions as "search_query: <text>".
    The two methods are separate so the prefixes cannot be mixed up.
    Requests use truncate=false, so a text longer than the model's context is an error
    instead of being silently cut.
    """

    def __init__(
        self,
        base_url: str,
        model: str = "nomic-embed-text",
        dimension: int = 768,
        batch_size: int = 16,
        timeout: float = 120.0,
        max_retries: int = 4,
        api_key: str = "",
        client=None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        parsed = urlparse(base_url or "")
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise EmbeddingError("EMBEDDING_BASE_URL must look like http://host:11434")
        if not model:
            raise EmbeddingError("EMBEDDING_MODEL is not set")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if dimension < 1:
            raise ValueError("dimension must be positive")
        self.model_name = model
        self.dimension = dimension
        self.profile = f"ollama|{model}|{dimension}|{NOMIC_PREPROCESSING}"
        self._url = base_url.rstrip("/") + "/api/embed"
        self._host = parsed.hostname + (f":{parsed.port}" if parsed.port else "")  # never log credentials in a URL
        self._batch_size = batch_size
        self._max_retries = max_retries
        self._sleep = sleep
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx2.Client(timeout=timeout, headers=headers)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if any(not t.strip() for t in texts):
            raise ValueError("cannot embed blank text")
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(self._embed([DOCUMENT_PREFIX + t for t in batch]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("cannot embed blank text")
        return self._embed([QUERY_PREFIX + text])[0]

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        payload = {"model": self.model_name, "input": inputs, "truncate": False}
        reason = "unknown"
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.post(self._url, json=payload)
            except httpx2.TimeoutException:
                reason = "timed out"
            except httpx2.ConnectError:
                reason = f"cannot connect to Ollama at {self._host}"
            except httpx2.HTTPError as exc:  # never include the message: it can echo the request
                raise EmbeddingError(f"Ollama request failed ({type(exc).__name__})") from exc
            else:
                code = response.status_code
                if code == 200:
                    return self._parse(response, len(inputs))
                if code == 404:
                    raise EmbeddingError(
                        f"Ollama returned 404: model '{self.model_name}' is not installed "
                        f"(run: ollama pull {self.model_name}) or EMBEDDING_BASE_URL is wrong"
                    )
                if code not in RETRY_STATUSES:
                    hint = " (a text may be longer than the model's context)" if code == 400 else ""
                    raise EmbeddingError(f"Ollama returned HTTP {code}{hint}")
                reason = f"HTTP {code}"
            if attempt < self._max_retries:
                delay = float(min(2**attempt, 30))
                logger.warning("Ollama embeddings failed (%s); retrying in %.0fs", reason, delay)
                self._sleep(delay)
        raise EmbeddingError(f"Ollama embeddings still failing after {self._max_retries + 1} attempts ({reason})")

    def _parse(self, response, expected: int) -> list[list[float]]:
        try:
            items = response.json().get("embeddings")
        except (ValueError, AttributeError):
            raise EmbeddingError("Ollama returned a response that is not valid JSON") from None
        if not isinstance(items, list) or len(items) != expected:
            raise EmbeddingError("Ollama returned the wrong number of vectors")
        vectors = []
        for item in items:
            if not isinstance(item, list) or not all(isinstance(x, (int, float)) for x in item):
                raise EmbeddingError("Ollama returned a malformed vector")
            if len(item) != self.dimension:
                raise EmbeddingError(
                    f"Ollama returned vectors of size {len(item)} but EMBEDDING_DIMENSION is {self.dimension}. "
                    f"Set EMBEDDING_DIMENSION={len(item)} and index into a new collection."
                )
            norm = math.sqrt(sum(x * x for x in item))
            if not norm or not math.isfinite(norm):
                raise EmbeddingError("Ollama returned an empty or invalid vector")
            vectors.append([x / norm for x in item])
        return vectors


class HashingEmbedder:
    """Offline stand-in: words are hashed into a fixed-size vector. For tests and development only."""

    model_name = "hashing-offline"

    def __init__(self, dimension: int = 64):
        self.dimension = dimension
        self.profile = f"hashing|{self.model_name}|{dimension}|none"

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
    if s.embedding_provider == "ollama":
        return OllamaEmbedder(
            base_url=s.embedding_base_url,
            model=s.embedding_model,
            dimension=s.embedding_dimension,
            batch_size=s.embedding_batch_size,
            timeout=s.embedding_timeout,
            api_key=s.embedding_api_key.get_secret_value(),
        )
    if s.embedding_provider == "hashing":
        return HashingEmbedder()
    raise EmbeddingError(f"Unsupported embedding provider: {s.embedding_provider} (use 'ollama')")