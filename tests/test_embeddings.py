import math
from types import SimpleNamespace

import pytest

from app.core.config import get_settings
from app.rag.embeddings import (
    EmbeddingError,
    GeminiEmbedder,
    HashingEmbedder,
    cosine_similarity,
    get_embedder,
)


@pytest.fixture(autouse=True)
def _fresh_settings():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


# ---------- Gemini (with a fake client, no network) ----------
class FakeGemini:
    """Pretends to be genai.Client. `errors` are raised in order, then calls succeed."""

    def __init__(self, errors=(), dim=128, size=None):
        self.errors, self.dim, self.size, self.calls = list(errors), dim, size, []
        self.models = self

    def embed_content(self, model, contents, config):
        self.calls.append((model, list(contents), config.task_type, config.output_dimensionality))
        if self.errors:
            raise self.errors.pop(0)
        n = len(contents) if self.size is None else self.size
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0] + [4.0] * (self.dim - 1)) for _ in range(n)])


class ApiError(Exception):
    def __init__(self, code):
        super().__init__("message that could contain the user text")
        self.code = code


def gemini(client, **kw):
    return GeminiEmbedder("key", dimension=kw.pop("dimension", 128), client=client, sleep=lambda s: None, **kw)


def test_gemini_uses_document_and_query_task_types_and_normalizes():
    client = FakeGemini()
    e = gemini(client)
    docs = e.embed_documents(["a", "b"])
    query = e.embed_query("q")
    assert [c[2] for c in client.calls] == ["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]
    assert client.calls[0][3] == 128 and len(docs) == 2 and len(query) == 128
    assert math.isclose(math.sqrt(sum(x * x for x in docs[0])), 1.0)


def test_gemini_batches_and_blank_text_is_refused():
    client = FakeGemini()
    gemini(client, batch_size=2).embed_documents(["a", "b", "c"])
    assert [len(c[1]) for c in client.calls] == [2, 1]
    with pytest.raises(ValueError):
        gemini(client).embed_documents(["a", " "])
    with pytest.raises(ValueError):
        gemini(client).embed_query("")


def test_gemini_retries_rate_limits_then_succeeds():
    client = FakeGemini(errors=[ApiError(429), ApiError(503)])
    assert len(gemini(client).embed_documents(["a"])) == 1
    assert len(client.calls) == 3


def test_gemini_gives_up_after_max_retries():
    client = FakeGemini(errors=[ApiError(429)] * 10)
    with pytest.raises(EmbeddingError, match="still failing.*429"):
        gemini(client, max_retries=2).embed_documents(["a"])
    assert len(client.calls) == 3


def test_gemini_errors_never_echo_sdk_message_or_text():
    with pytest.raises(EmbeddingError) as err:
        gemini(FakeGemini(errors=[ApiError(403)])).embed_documents(["secret text"])
    assert "403" in str(err.value) and "LLM_API_KEY" in str(err.value)
    assert "secret" not in str(err.value) and "could contain" not in str(err.value)
    with pytest.raises(EmbeddingError, match="ValueError"):
        gemini(FakeGemini(errors=[ValueError("x")])).embed_query("q")


def test_gemini_rejects_wrong_counts_and_sizes():
    with pytest.raises(EmbeddingError, match="wrong number"):
        gemini(FakeGemini(size=1)).embed_documents(["a", "b"])
    with pytest.raises(EmbeddingError, match="unexpected size"):
        gemini(FakeGemini(dim=64)).embed_query("q")


def test_gemini_needs_key_and_valid_dimension():
    with pytest.raises(EmbeddingError, match="LLM_API_KEY"):
        GeminiEmbedder("")
    with pytest.raises(ValueError):
        GeminiEmbedder("k", dimension=50, client=FakeGemini())
    with pytest.raises(ValueError):
        GeminiEmbedder("k", batch_size=0, client=FakeGemini())


# ---------- offline embedder and helpers ----------
def test_hashing_embedder_is_deterministic_and_ranks_related_text_higher():
    h = HashingEmbedder()
    q = h.embed_query("hardware requirements for the backup server")
    related = h.embed_query("Backup server hardware requirements: CPU and memory")
    unrelated = h.embed_query("recipe for tomato soup with basil")
    assert q == h.embed_query("hardware requirements for the backup server")
    assert len(q) == 64 == h.dimension
    assert cosine_similarity(q, related) > cosine_similarity(q, unrelated)
    assert abs(sum(x * x for x in q) - 1.0) < 1e-9


def test_cosine_similarity_basics():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([0, 0], [1, 1]) == 0.0


# ---------- provider selection ----------
def test_get_embedder_selects_gemini(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setenv("EMBEDDING_MODEL", "gemini-embedding-001")
    monkeypatch.setenv("EMBEDDING_DIMENSION", "768")
    monkeypatch.setenv("LLM_API_KEY", "fake")
    embedder = get_embedder()
    assert isinstance(embedder, GeminiEmbedder)
    assert embedder.dimension == 768 and embedder.model_name == "gemini-embedding-001"


def test_get_embedder_gemini_without_key_is_reported(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_API_KEY", "")
    with pytest.raises(EmbeddingError, match="LLM_API_KEY"):
        get_embedder()


def test_get_embedder_hashing_and_unknown_provider(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    assert isinstance(get_embedder(), HashingEmbedder)
    get_settings.cache_clear()
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mistral")  # no longer supported
    with pytest.raises(EmbeddingError, match="Unsupported"):
        get_embedder()