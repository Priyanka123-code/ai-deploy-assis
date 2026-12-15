"""Turn text into embeddings (lists of numbers that capture meaning).

MistralEmbedder calls Mistral's embeddings API. HashingEmbedder is an offline stand-in
for tests and development without a key; it only knows about shared words.
"""
import hashlib
import json
import logging
import math
import re
import time
import urllib.error
import urllib.request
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


# transport(url, headers, payload, timeout) -> (status, lower-cased response headers, body bytes)
Transport = Callable[[str, dict, dict, float], tuple[int, dict, bytes]]


def _urllib_transport(url: str, headers: dict, payload: dict, timeout: float) -> tuple[int, dict, bytes]:
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise EmbeddingError(f"Could not reach the embedding service ({type(exc).__name__})") from exc


class MistralEmbedder:
    def __init__(
        self,
        api_key: str,
        model: str = "mistral-embed",
        batch_size: int = 16,
        max_retries: int = 5,
        timeout: float = 60.0,
        base_url: str = "https://api.mistral.ai/v1",
        transport: Transport = _urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not api_key:
            raise EmbeddingError("MISTRAL_API_KEY is not set")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.model_name = model
        self.dimension: int | None = None
        self._key = api_key
        self._batch_size = batch_size
        self._max_retries = max_retries
        self._timeout = timeout
        self._url = base_url.rstrip("/") + "/embeddings"
        self._transport = transport
        self._sleep = sleep

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if any(not t.strip() for t in texts):
            raise ValueError("cannot embed blank text")
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self._batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("cannot embed blank text")
        return self._embed_batch([text])[0]

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"}
        payload = {"model": self.model_name, "input": batch}
        status = 0
        for attempt in range(self._max_retries + 1):
            status, resp_headers, body = self._transport(self._url, headers, payload, self._timeout)
            if status == 200:
                return self._parse(body, len(batch))
            if status not in RETRY_STATUSES:
                hint = " (check MISTRAL_API_KEY)" if status in (401, 403) else ""
                raise EmbeddingError(f"Embedding API returned HTTP {status}{hint}{self._account_message(status, body)}")
            if attempt < self._max_retries:
                delay = self._retry_delay(resp_headers, attempt)
                logger.warning("Embedding API returned %s; retrying in %.0fs", status, delay)
                self._sleep(delay)
        raise EmbeddingError(f"Embedding API still failing after {self._max_retries + 1} attempts (HTTP {status})")

    @staticmethod
    def _account_message(status: int, body: bytes) -> str:
        """Mistral's own explanation for key, permission and billing errors (401, 402, 403).

        Other statuses are left out so a message can never echo the text we sent.
        """
        if status not in (401, 402, 403):
            return ""
        try:
            message = json.loads(body).get("message")
        except (ValueError, AttributeError):
            return ""
        return f": {str(message)[:200]}" if message else ""

    @staticmethod
    def _retry_delay(headers: dict, attempt: int) -> float:
        retry_after = headers.get("retry-after", "")
        if retry_after.isdigit():
            return min(float(retry_after), 60.0)
        return float(min(2**attempt, 30))

    def _parse(self, body: bytes, expected: int) -> list[list[float]]:
        try:
            items = sorted(json.loads(body)["data"], key=lambda item: item["index"])
            vectors = [[float(x) for x in item["embedding"]] for item in items]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingError("Embedding API returned an unexpected response") from exc
        if [item["index"] for item in items] != list(range(expected)):
            raise EmbeddingError("Embedding API returned the wrong number of vectors")
        for vector in vectors:
            if self.dimension is None:
                self.dimension = len(vector)
            if len(vector) != self.dimension or not vector:
                raise EmbeddingError("Embedding size changed between requests")
        return vectors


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
                    delay = float(min(2**attempt, 30))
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
        if s.embedding_model.startswith("mistral"):
            raise EmbeddingError("EMBEDDING_MODEL must be a Gemini model, e.g. gemini-embedding-001")
        return GeminiEmbedder(
            api_key=s.llm_api_key.get_secret_value(),
            model=s.embedding_model,
            dimension=s.embedding_dimension,
            batch_size=s.embedding_batch_size,
        )
    if s.embedding_provider == "mistral":
        return MistralEmbedder(
            api_key=s.mistral_api_key.get_secret_value(),
            model=s.embedding_model,
            batch_size=s.embedding_batch_size,
        )
    if s.embedding_provider == "hashing":
        return HashingEmbedder()
    raise EmbeddingError(f"Unsupported embedding provider: {s.embedding_provider}")

