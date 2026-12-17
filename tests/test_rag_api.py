import io

import pymupdf
import pytest
from docx import Document as DocxDocument
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.documents import router as documents_router
from app.api.rag import get_embedder_dependency, router as rag_router
from app.core.config import get_settings
from app.database.models import Base
from app.database.session import get_db
from app.rag.embeddings import EmbeddingError, HashingEmbedder
from app.rag.vector_store import VectorStore, VectorStoreError, get_store

_engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
Base.metadata.create_all(_engine)
_Session = sessionmaker(bind=_engine)
_store = VectorStore(QdrantClient(":memory:"), "api_test")


def _db():
    db = _Session()
    try:
        yield db
    finally:
        db.close()


app = FastAPI()
app.include_router(documents_router)
app.include_router(rag_router)
app.dependency_overrides[get_db] = _db
app.dependency_overrides[get_store] = lambda: _store
app.dependency_overrides[get_embedder_dependency] = lambda: HashingEmbedder()
client = TestClient(app)


@pytest.fixture(autouse=True)
def _tmp_storage(monkeypatch, tmp_path):
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
    # put the normal fakes back, so one failing test cannot break the tests after it
    app.dependency_overrides[get_store] = lambda: _store
    app.dependency_overrides[get_embedder_dependency] = lambda: HashingEmbedder()


def upload_pdf():
    pdf = pymupdf.open()
    pdf.new_page().insert_textbox(pymupdf.Rect(40, 40, 560, 800), "Backup proxy requirements and ports. " * 10)
    data = pdf.tobytes()
    r = client.post("/documents", files={"file": ("g.pdf", data)}, data={"document_type": "manual", "oem": "Veeam"})
    assert r.status_code == 201
    return r.json()["id"]


def test_health_ingest_and_delete_flow():
    assert client.get("/rag/health").json()["status"] == "ok"
    doc_id = upload_pdf()
    r = client.post("/rag/ingest", json={"document_id": doc_id})
    assert r.status_code == 200 and r.json()["chunks_indexed"] >= 1
    assert client.get("/rag/health").json()["points"] == r.json()["chunks_indexed"]
    deleted = client.delete(f"/rag/documents/{doc_id}")
    assert deleted.status_code == 200 and deleted.json()["deleted_points"] == r.json()["chunks_indexed"]
    assert client.delete(f"/rag/documents/{doc_id}").json()["deleted_points"] == 0


def test_ingest_error_cases():
    missing = "00000000-0000-0000-0000-000000000000"
    assert client.post("/rag/ingest", json={"document_id": missing}).status_code == 404
    doc_id = upload_pdf()
    assert client.post("/rag/ingest", json={"document_id": doc_id, "page_from": 5, "page_to": 2}).status_code == 422
    assert client.post("/rag/ingest", json={"document_id": doc_id, "page_from": 0}).status_code == 422
    assert client.post("/rag/ingest", json={"document_id": doc_id, "page_from": 9}).status_code == 422  # no pages there
    d = DocxDocument()
    d.add_paragraph("x")
    buf = io.BytesIO()
    d.save(buf)
    # a DOCX has no page numbers, so a page range matches nothing
    docx_id = client.post("/documents", files={"file": ("a.docx", buf.getvalue())}).json()["id"]
    assert client.post("/rag/ingest", json={"document_id": docx_id, "page_from": 1}).status_code == 422


def test_embedding_and_database_failures_map_to_http_errors():
    doc_id = upload_pdf()

    class Failing(HashingEmbedder):
        def embed_documents(self, texts):
            raise EmbeddingError("Embedding API returned HTTP 402")

    app.dependency_overrides[get_embedder_dependency] = lambda: Failing()
    r = client.post("/rag/ingest", json={"document_id": doc_id})
    assert r.status_code == 502 and "402" in r.json()["detail"]

    def not_configured():
        raise HTTPException(503, "LLM_API_KEY is not set")

    app.dependency_overrides[get_embedder_dependency] = not_configured
    assert client.post("/rag/ingest", json={"document_id": doc_id}).status_code == 503
    app.dependency_overrides[get_embedder_dependency] = lambda: HashingEmbedder()

    class DownStore:
        def health(self):
            raise VectorStoreError("down")

        def delete_document(self, _):
            raise VectorStoreError("down")

    app.dependency_overrides[get_store] = lambda: DownStore()
    assert client.get("/rag/health").status_code == 503
    assert client.delete(f"/rag/documents/{doc_id}").status_code == 503
    app.dependency_overrides[get_store] = lambda: _store

def test_search_returns_ranked_evidence_and_respects_filters():
    doc_id = upload_pdf()
    client.post("/rag/ingest", json={"document_id": doc_id})
    r = client.post("/rag/search", json={"query": "backup proxy requirements and ports", "top_k": 2})
    body = r.json()
    assert r.status_code == 200 and body["count"] == len(body["results"]) >= 1
    first = body["results"][0]
    assert first["oem"] == "Veeam" and first["page_number"] == 1 and "proxy" in first["text"].lower()
    nothing = client.post("/rag/search", json={"query": "backup proxy", "filters": {"oem": "Nobody"}})
    assert nothing.status_code == 200 and nothing.json() == {"query": "backup proxy", "count": 0, "results": []}
    only_doc = client.post("/rag/search", json={"query": "backup proxy", "filters": {"document_id": doc_id}})
    assert only_doc.json()["count"] >= 1
    client.delete(f"/rag/documents/{doc_id}")


def test_search_validates_input_and_maps_failures():
    assert client.post("/rag/search", json={"query": "ab"}).status_code == 422
    assert client.post("/rag/search", json={"query": "x" * 1001}).status_code == 422
    assert client.post("/rag/search", json={"query": "valid question", "top_k": 0}).status_code == 422
    assert client.post("/rag/search", json={"query": "valid question", "top_k": 21}).status_code == 422
    assert client.post("/rag/search", json={"query": "valid question", "min_score": 1.5}).status_code == 422
    assert client.post("/rag/search", json={"query": "valid question", "filters": {"nope": "x"}}).status_code == 200

    class Failing(HashingEmbedder):
        def embed_query(self, text):
            raise EmbeddingError("Ollama embeddings failed: HTTP 503")

    app.dependency_overrides[get_embedder_dependency] = lambda: Failing()
    assert client.post("/rag/search", json={"query": "valid question"}).status_code == 502
    app.dependency_overrides[get_embedder_dependency] = lambda: HashingEmbedder()

    class DownStore:
        def assert_compatible(self, profile):
            pass

        def search(self, *a, **k):
            raise VectorStoreError("down")

    app.dependency_overrides[get_store] = lambda: DownStore()
    assert client.post("/rag/search", json={"query": "valid question"}).status_code == 503
    app.dependency_overrides[get_store] = lambda: _store

    

# ---------- /rag/query ----------
import json as _json

from fastapi import HTTPException as _HTTPException

from app.llm.base import LLMError
from app.llm.factory import get_llm


class QueryLLM:
    model_name = "fake-model"

    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.calls = reply, error, 0

    def complete(self, system, user):
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply


GOOD = _json.dumps({"found": True, "answer": "Check the ports.",
                    "citations": [{"chunk": 1, "quote": "Backup proxy requirements and ports."}], "notes": None})


def test_query_answers_with_sources_and_not_found_without_llm_call():
    # empty index: nothing to retrieve, so the model must not be called
    llm = QueryLLM(GOOD)
    app.dependency_overrides[get_llm] = lambda: llm
    empty = client.post("/rag/query", json={"question": "What ports does the proxy need?", "min_score": 0.0})
    assert empty.status_code == 200 and empty.json()["found"] is False and llm.calls == 0

    doc_id = upload_pdf()
    client.post("/rag/ingest", json={"document_id": doc_id})
    r = client.post("/rag/query", json={"question": "What ports does the backup proxy need?", "min_score": 0.0})
    body = r.json()
    assert r.status_code == 200 and body["found"] and body["answer"] == "Check the ports."
    assert body["sources"][0]["quote_verified"] and body["sources"][0]["page_number"] == 1
    assert body["question"].startswith("What ports") and llm.calls == 1
    client.delete(f"/rag/documents/{doc_id}")
    app.dependency_overrides.pop(get_llm, None)


def test_query_error_mapping():
    doc_id = upload_pdf()
    client.post("/rag/ingest", json={"document_id": doc_id})
    body = {"question": "What ports does the backup proxy need?", "min_score": 0.0}

    app.dependency_overrides[get_llm] = lambda: QueryLLM(error=LLMError("quota exceeded for key abc"))
    r = client.post("/rag/query", json=body)
    assert r.status_code == 502 and "abc" not in r.text

    app.dependency_overrides[get_llm] = lambda: QueryLLM("garbage")
    assert client.post("/rag/query", json=body).status_code == 502

    def not_configured():
        raise _HTTPException(503, "LLM is not configured")

    app.dependency_overrides[get_llm] = not_configured
    assert client.post("/rag/query", json=body).status_code == 503

    app.dependency_overrides[get_llm] = lambda: QueryLLM(GOOD)
    assert client.post("/rag/query", json={"question": "ab"}).status_code == 422
    assert client.post("/rag/query", json={"question": "x" * 1001}).status_code == 422
    client.delete(f"/rag/documents/{doc_id}")
    app.dependency_overrides.pop(get_llm, None)