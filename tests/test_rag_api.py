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
        raise HTTPException(503, "MISTRAL_API_KEY is not set")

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