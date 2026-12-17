import json
import math

import httpx2
import pytest

from app.core.config import get_settings
from app.rag.embeddings import (
    DOCUMENT_PREFIX,
    QUERY_PREFIX,
    EmbeddingError,
    HashingEmbedder,
    OllamaEmbedder,
    cosine_similarity,
    get_embedder,
)

URL = "http://ollama.test:11434"


@pytest.fixture(autouse=True)
def _fresh_settings():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class FakeOllama:
    """Stands in for the Ollama server through httpx2's mock transport. `script` entries are consumed
    in order: an Exception is raised, an int is returned as an HTTP status, a dict is a JSON reply."""

    def __init__(self, script=(), dim=768):
        self.script, self.dim, self.requests = list(script), dim, []

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append((str(request.url), body, dict(request.headers)))
        if self.script:
            step = self.script.pop(0)
            if isinstance(step, Exception):
                raise step
            if isinstance(step, int):
                return httpx2.Response(step, json={"error": "secret text that must never be echoed"})
            if isinstance(step, dict):
                return httpx2.Response(200, json=step)
            if isinstance(step, bytes):
                return httpx2.Response(200, content=step)
        return httpx2.Response(200, json={"model": body["model"], "embeddings": [[3.0] + [4.0] * (self.dim - 1)] * len(body["input"])})

    def embedder(self, **kw):
        sleeps = []
        client = httpx2.Client(transport=httpx2.MockTransport(self.handler))
        e = OllamaEmbedder(URL, client=client, sleep=sleeps.append, **kw)
        e.sleeps = sleeps
        return e


# ---------- Ollama: requests ----------
def test_single_and_batch_use_the_embed_endpoint_and_model():
    fake = FakeOllama()
    e = fake.embedder()
    assert len(e.embed_query("what ports?")) == 768
    docs = e.embed_documents(["one", "two", "three"])
    assert len(docs) == 3 and all(len(v) == 768 for v in docs)
    url, body, _ = fake.requests[0]
    assert url == URL + "/api/embed" and body["model"] == "nomic-embed-text" and body["truncate"] is False


def test_document_and_query_prefixes_are_applied_exactly():
    fake = FakeOllama()
    e = fake.embedder()
    e.embed_documents(["Install the proxy."])
    e.embed_query("How do I install the proxy?")
    assert fake.requests[0][1]["input"] == ["search_document: Install the proxy."]
    assert fake.requests[1][1]["input"] == ["search_query: How do I install the proxy?"]
    assert DOCUMENT_PREFIX == "search_document: " and QUERY_PREFIX == "search_query: "


def test_documents_are_sent_in_batches_in_order():
    fake = FakeOllama()
    e = fake.embedder(batch_size=2)
    vectors = e.embed_documents(["a", "b", "c", "d", "e"])
    assert len(vectors) == 5
    assert [len(r[1]["input"]) for r in fake.requests] == [2, 2, 1]
    assert fake.requests[2][1]["input"] == ["search_document: e"]


def test_vectors_are_normalized_and_blank_text_is_refused():
    e = FakeOllama().embedder()
    assert math.sqrt(sum(x * x for x in e.embed_query("x"))) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        e.embed_documents(["ok", "  "])
    with pytest.raises(ValueError):
        e.embed_query("")


def test_api_key_is_sent_as_bearer_token_only_when_set():
    fake = FakeOllama()
    client = httpx2.Client(transport=httpx2.MockTransport(fake.handler), headers={"Authorization": "Bearer abc"})
    OllamaEmbedder(URL, client=client).embed_query("x")
    assert fake.requests[0][2]["authorization"] == "Bearer abc"


# ---------- Ollama: validation ----------
def test_wrong_dimension_is_reported_with_the_fix():
    e = FakeOllama(dim=384).embedder()
    with pytest.raises(EmbeddingError, match="size 384.*EMBEDDING_DIMENSION is 768.*new collection"):
        e.embed_query("x")


def test_invalid_responses_are_rejected():
    for reply in (b"not json", {"embeddings": []}, {"nothing": 1}, {"embeddings": [["a", "b"]]}, {"embeddings": [[0.0] * 768]}):
        e = FakeOllama([reply]).embedder()
        with pytest.raises(EmbeddingError):
            e.embed_query("x")


# ---------- Ollama: failures ----------
def test_connection_failure_is_retried_then_reported_without_text():
    fake = FakeOllama([httpx2.ConnectError("boom with secret text")] * 5)
    e = fake.embedder(max_retries=4)
    with pytest.raises(EmbeddingError, match="still failing after 5 attempts.*cannot connect to Ollama at ollama.test:11434") as err:
        e.embed_query("confidential sentence")
    assert "confidential" not in str(err.value) and "secret" not in str(err.value)
    assert e.sleeps == [1.0, 2.0, 4.0, 8.0]  # exponential backoff


def test_timeout_is_retried_and_can_recover():
    fake = FakeOllama([httpx2.ReadTimeout("slow"), 503])
    e = fake.embedder()
    assert len(e.embed_query("x")) == 768
    assert len(fake.requests) == 3 and len(e.sleeps) == 2


def test_timeout_that_never_recovers_is_reported():
    e = FakeOllama([httpx2.ReadTimeout("slow")] * 3).embedder(max_retries=2)
    with pytest.raises(EmbeddingError, match="timed out"):
        e.embed_query("x")


def test_missing_model_and_other_http_errors_are_not_retried():
    fake = FakeOllama([404])
    with pytest.raises(EmbeddingError, match="ollama pull nomic-embed-text"):
        fake.embedder().embed_query("x")
    assert len(fake.requests) == 1
    fake = FakeOllama([400])
    with pytest.raises(EmbeddingError, match="HTTP 400.*context") as err:
        fake.embedder().embed_query("x")
    assert "secret text" not in str(err.value) and len(fake.requests) == 1


def test_construction_checks():
    with pytest.raises(EmbeddingError, match="EMBEDDING_BASE_URL"):
        OllamaEmbedder("localhost:11434")
    with pytest.raises(EmbeddingError, match="EMBEDDING_MODEL"):
        OllamaEmbedder(URL, model="")
    with pytest.raises(ValueError):
        OllamaEmbedder(URL, batch_size=0)


def test_profile_names_provider_model_size_and_preprocessing():
    assert OllamaEmbedder(URL).profile == "ollama|nomic-embed-text|768|nomic-prefixes-v1"
    assert OllamaEmbedder(URL, model="other", dimension=384).profile != OllamaEmbedder(URL).profile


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
def test_default_provider_is_ollama_with_nomic(monkeypatch):
    from app.core.config import Settings

    for name in ("EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "EMBEDDING_BASE_URL", "EMBEDDING_DIMENSION", "EMBEDDING_DIMENSIONS"):
        monkeypatch.delenv(name, raising=False)
    s = Settings(_env_file=None)  # ignore the developer's own .env
    assert (s.embedding_provider, s.embedding_model, s.embedding_dimension) == ("ollama", "nomic-embed-text", 768)
    assert s.embedding_base_url == "http://localhost:11434"


def test_get_embedder_selects_ollama_from_configuration(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("EMBEDDING_MODEL", "nomic-embed-text")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://internal-embedding-server:11434")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "768")
    embedder = get_embedder()
    assert isinstance(embedder, OllamaEmbedder)
    assert embedder._url == "http://internal-embedding-server:11434/api/embed"
    assert embedder.dimension == 768 and embedder.model_name == "nomic-embed-text"


def test_singular_dimension_name_still_works(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")
    monkeypatch.delenv("EMBEDDING_DIMENSIONS", raising=False)
    monkeypatch.setenv("EMBEDDING_DIMENSION", "512")
    assert get_embedder().dimension == 512


def test_get_embedder_hashing_and_unsupported_providers(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    assert isinstance(get_embedder(), HashingEmbedder)
    for name in ("gemini", "mistral", "nonsense"):
        get_settings.cache_clear()
        monkeypatch.setenv("EMBEDDING_PROVIDER", name)
        with pytest.raises(EmbeddingError, match="Unsupported embedding provider"):
            get_embedder()


def test_bad_base_url_in_configuration_is_reported(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "not-a-url")
    with pytest.raises(EmbeddingError, match="EMBEDDING_BASE_URL"):
        get_embedder()