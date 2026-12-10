import io
import uuid

from docx import Document as DocxDocument
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.documents import router
from app.core.config import get_settings
from app.database.models import Base, Document
from app.database.session import get_db
from app.ingestion.chunking import Chunk
from app.rag.metadata import build_chunk_metadata, chunk_point_id, source_reference


def _doc(**over):
    base = dict(id=uuid.uuid4(), original_filename="guide.pdf", document_type="manual", oem="Veeam",
                product_name="Veeam Backup & Replication", product_version="13.1.1.18",
                operating_system=None, document_version=None)
    base.update(over)
    return Document(**base)


def test_metadata_has_all_fields_and_keeps_unknowns_as_none():
    doc = _doc()
    meta = build_chunk_metadata(doc, Chunk(index=3, text="x", page=22, section="About"))
    assert meta["oem"] == "Veeam" and meta["product_version"] == "13.1.1.18"
    assert meta["operating_system"] is None and meta["document_version"] is None
    assert meta["page_number"] == 22 and meta["section_heading"] == "About"
    assert meta["chunk_id"] == f"{doc.id}:3"
    assert set(meta) == {"document_id", "document_name", "document_type", "oem", "product_name",
                         "product_version", "operating_system", "document_version", "page_number",
                         "section_heading", "chunk_index", "chunk_id", "source_reference"}


def test_source_reference_skips_missing_parts():
    doc = _doc()
    assert source_reference(doc, Chunk(0, "x", 22, "About")) == 'guide.pdf (version 13.1.1.18), p. 22, section "About"'
    assert source_reference(doc, Chunk(0, "x", None, None)) == "guide.pdf (version 13.1.1.18)"
    bare = _doc(product_version=None)
    assert source_reference(bare, Chunk(0, "x", 5, None)) == "guide.pdf, p. 5"
    assert source_reference(_doc(document_version="r2"), Chunk(0, "x", 1, None)).startswith("guide.pdf (version r2)")


def test_point_ids_are_stable_and_distinct():
    a, b = uuid.uuid4(), uuid.uuid4()
    assert chunk_point_id(a, 1) == chunk_point_id(a, 1)
    assert chunk_point_id(a, 1) != chunk_point_id(a, 2)
    assert chunk_point_id(a, 1) != chunk_point_id(b, 1)
    uuid.UUID(chunk_point_id(a, 1))  # valid UUID text


# ---- upload API ----
_engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
Base.metadata.create_all(_engine)
_Session = sessionmaker(bind=_engine)


def _db():
    db = _Session()
    try:
        yield db
    finally:
        db.close()


app = FastAPI()
app.include_router(router)
app.dependency_overrides[get_db] = _db
client = TestClient(app)


def _docx_bytes():
    d = DocxDocument()
    d.add_paragraph("Install the backup server.")
    b = io.BytesIO()
    d.save(b)
    return b.getvalue()


def _use_tmp(monkeypatch, tmp_path):
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path))
    get_settings.cache_clear()


def test_upload_stores_metadata(monkeypatch, tmp_path):
    _use_tmp(monkeypatch, tmp_path)
    r = client.post("/documents", files={"file": ("m.docx", _docx_bytes())},
                    data={"document_type": "manual", "oem": " Veeam ", "product_version": "13.1.1.18",
                          "operating_system": "   "})
    assert r.status_code == 201
    body = r.json()
    assert body["document_type"] == "manual" and body["oem"] == "Veeam"
    assert body["product_version"] == "13.1.1.18" and body["operating_system"] is None
    assert client.get(f"/documents/{body['id']}").json()["oem"] == "Veeam"


def test_upload_without_metadata_leaves_nulls(monkeypatch, tmp_path):
    _use_tmp(monkeypatch, tmp_path)
    body = client.post("/documents", files={"file": ("m.docx", _docx_bytes())}).json()
    assert body["document_type"] is None and body["oem"] is None and body["product_name"] is None


def test_invalid_document_type_is_rejected(monkeypatch, tmp_path):
    _use_tmp(monkeypatch, tmp_path)
    r = client.post("/documents", files={"file": ("m.docx", _docx_bytes())}, data={"document_type": "banana"})
    assert r.status_code == 422