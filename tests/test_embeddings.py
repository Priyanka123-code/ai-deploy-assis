import json

import pytest

from app.core.config import get_settings
from app.rag.embeddings import (
    EmbeddingError,
    HashingEmbedder,
    MistralEmbedder,
    cosine_similarity,
    get_embedder,
)


@pytest.fixture(autouse=True)
def _fresh_settings():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class FakeTransport:
    """Pretends to be Mistral. `script` is a list of (status, headers) used in order; then 200."""

    def __init__(self, script=(), dim=4, shuffle=False):
        self.script, self.dim, self.shuffle, self.calls = list(script), dim, shuffle, []

    def __call__(self, url, headers, payload, timeout):
        self.calls.append((url, headers, payload))
        if self.script:
            status, resp_headers = self.script.pop(0)
            if status != 200:
                return status, resp_headers, b'{"message": "nope"}'
        data = [{"object": "embedding", "index": i, "embedding": [float(ord(t[0]))] + [float(i)] * (self.dim - 1)}
                for i, t in enumerate(payload["input"])]
        if self.shuffle:
            data.reverse()
        return 200, {}, json.dumps({"data": data}).encode()


def make(transport, **kw):
    sleeps = []
    emb = MistralEmbedder("secret-key-123", transport=transport, sleep=sleeps.append, **kw)
    return emb, sleeps


def test_batches_are_split_and_order_is_kept():
    t = FakeTransport()
    emb, _ = make(t, batch_size=2)
    texts = ["alpha", "bravo", "charlie", "delta", "echo"]
    out = emb.embed_documents(texts)
    assert len(t.calls) == 3
    assert [v[0] for v in out] == [float(ord(x[0])) for x in texts]
    assert emb.dimension == 4


def test_out_of_order_response_is_sorted_by_index():
    emb, _ = make(FakeTransport(shuffle=True))
    out = emb.embed_documents(["alpha", "bravo", "charlie"])
    assert [v[0] for v in out] == [97.0, 98.0, 99.0]


def test_request_has_model_input_and_bearer_key():
    t = FakeTransport()
    emb, _ = make(t)
    emb.embed_query("hello world")
    url, headers, payload = t.calls[0]
    assert url == "https://api.mistral.ai/v1/embeddings"
    assert headers["Authorization"] == "Bearer secret-key-123"
    assert payload == {"model": "mistral-embed", "input": ["hello world"]}


def test_retries_rate_limit_then_succeeds():
    t = FakeTransport(script=[(429, {"retry-after": "7"}), (503, {})])
    emb, sleeps = make(t)
    assert emb.embed_query("hello")
    assert len(t.calls) == 3
    assert sleeps == [7.0, 2.0]  # Retry-After honoured; then 2**attempt backoff


def test_gives_up_after_max_retries():
    t = FakeTransport(script=[(503, {})] * 10)
    emb, _ = make(t, max_retries=2)
    with pytest.raises(EmbeddingError, match="3 attempts.*503"):
        emb.embed_query("hello")
    assert len(t.calls) == 3


def test_auth_error_is_not_retried_and_does_not_leak_key():
    t = FakeTransport(script=[(401, {})])
    emb, _ = make(t)
    with pytest.raises(EmbeddingError) as err:
        emb.embed_query("hello")
    assert len(t.calls) == 1
    assert "401" in str(err.value) and "secret-key-123" not in str(err.value)


def test_billing_error_shows_mistrals_message_but_other_errors_do_not_echo_input():
    def reply(status, body):
        return lambda *a: (status, {}, body)

    emb, _ = make(reply(402, b'{"message": "Plan has no API usage", "code": 2314}'))
    with pytest.raises(EmbeddingError) as err:
        emb.embed_query("hello")
    assert "402" in str(err.value) and "Plan has no API usage" in str(err.value)
    assert "secret-key-123" not in str(err.value)

    emb, _ = make(reply(422, b'{"message": "bad input: my private text"}'))
    with pytest.raises(EmbeddingError) as err:
        emb.embed_query("my private text")
    assert "422" in str(err.value) and "private" not in str(err.value)

def test_bad_responses_are_rejected():
    def bad(body):
        return lambda *a: (200, {}, body)

    for body in [b"not json", b"{}", json.dumps({"data": [{"index": 0, "embedding": [1.0]}]}).encode()]:
        emb, _ = make(bad(body))
        with pytest.raises(EmbeddingError):
            emb.embed_documents(["a", "b"])  # one vector for two inputs, or garbage


def test_dimension_change_is_rejected():
    emb, _ = make(FakeTransport(dim=4))
    emb.embed_query("hello")
    emb._transport = FakeTransport(dim=8)
    with pytest.raises(EmbeddingError, match="size changed"):
        emb.embed_query("hello")


def test_empty_list_makes_no_call_and_blank_text_is_refused():
    t = FakeTransport()
    emb, _ = make(t)
    assert emb.embed_documents([]) == [] and t.calls == []
    with pytest.raises(ValueError):
        emb.embed_documents(["fine", "   "])
    with pytest.raises(ValueError):
        emb.embed_query("")


def test_missing_key_is_reported():
    with pytest.raises(EmbeddingError, match="MISTRAL_API_KEY"):
        MistralEmbedder("")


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


def test_get_embedder_from_settings(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mistral")
    monkeypatch.setenv("EMBEDDING_MODEL", "mistral-embed")
    monkeypatch.setenv("MISTRAL_API_KEY", "")
    with pytest.raises(EmbeddingError, match="MISTRAL_API_KEY"):
        get_embedder()
    monkeypatch.setenv("MISTRAL_API_KEY", "abc")
    get_settings.cache_clear()
    emb = get_embedder()
    assert isinstance(emb, MistralEmbedder) and emb.model_name == "mistral-embed"
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    get_settings.cache_clear()
    assert isinstance(get_embedder(), HashingEmbedder)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "banana")
    get_settings.cache_clear()
    with pytest.raises(EmbeddingError, match="Unsupported"):
        get_embedder()





# ---------- Gemini ----------
import math
from types import SimpleNamespace

from app.rag.embeddings import GeminiEmbedder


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


def test_get_embedder_selects_gemini(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setenv("EMBEDDING_MODEL", "gemini-embedding-001")
    monkeypatch.setenv("LLM_API_KEY", "fake")
    embedder = get_embedder()
    assert isinstance(embedder, GeminiEmbedder) and embedder.dimension == 768
    get_settings.cache_clear()
    monkeypatch.setenv("EMBEDDING_MODEL", "mistral-embed")
    with pytest.raises(EmbeddingError, match="Gemini model"):
        get_embedder()