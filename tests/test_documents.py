import io
import fitz
from docx import Document
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openpyxl import Workbook

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.documents import router
from app.core.config import get_settings
from app.database.models import Base
from app.database.session import get_db

app = FastAPI()
app.include_router(router)

# Tests use in-memory SQLite so they never touch the real PostgreSQL database.
_engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
Base.metadata.create_all(_engine)
_Session = sessionmaker(bind=_engine)


def _override_db():
    db = _Session()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = _override_db
client = TestClient(app)


def _use_tmp(monkeypatch, tmp_path, mb=20):
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("MAX_UPLOAD_MB", str(mb))
    get_settings.cache_clear()


def _pdf_bytes(text):
    d = fitz.open(); d.new_page().insert_text((72, 72), text)
    return d.tobytes()


def _docx_bytes():
    d = Document(); d.add_paragraph("Install Veeam Backup Server")
    t = d.add_table(rows=1, cols=2); t.rows[0].cells[0].text = "Proxy"; t.rows[0].cells[1].text = "Configure"
    b = io.BytesIO(); d.save(b); return b.getvalue()


def _xlsx_bytes():
    w = Workbook(); w.active.append(["Task", "Owner"]); w.active.append(["Repo", "Asha"])
    b = io.BytesIO(); w.save(b); return b.getvalue()


def test_pdf(monkeypatch, tmp_path):
    _use_tmp(monkeypatch, tmp_path)
    r = client.post("/documents", files={"file": ("sow.pdf", _pdf_bytes("Install Veeam Backup Server and repository now"))})
    assert r.status_code == 201 and r.json()["needs_ocr"] is False
    assert "Veeam" in (tmp_path / "text" / f"{r.json()['id']}.txt").read_text()


def test_docx_includes_table(monkeypatch, tmp_path):
    _use_tmp(monkeypatch, tmp_path)
    r = client.post("/documents", files={"file": ("sow.docx", _docx_bytes())})
    text = (tmp_path / "text" / f"{r.json()['id']}.txt").read_text()
    assert "Install Veeam" in text and "Proxy | Configure" in text


def test_xlsx(monkeypatch, tmp_path):
    _use_tmp(monkeypatch, tmp_path)
    r = client.post("/documents", files={"file": ("sow.xlsx", _xlsx_bytes())})
    assert "Repo | Asha" in (tmp_path / "text" / f"{r.json()['id']}.txt").read_text()


def test_rejects_bad_type_fake_content_and_big_file(monkeypatch, tmp_path):
    _use_tmp(monkeypatch, tmp_path, mb=1)
    assert client.post("/documents", files={"file": ("a.exe", b"MZ")}).status_code == 400
    assert client.post("/documents", files={"file": ("a.pdf", b"not a pdf")}).status_code == 400
    assert client.post("/documents", files={"file": ("a.pdf", b"%PDF" + b"0" * 2_000_000)}).status_code == 413


def test_scanned_pdf_flagged(monkeypatch, tmp_path):
    _use_tmp(monkeypatch, tmp_path)
    d = fitz.open(); d.new_page()
    r = client.post("/documents", files={"file": ("scan.pdf", d.tobytes())})
    assert r.json()["needs_ocr"] is True

def test_record_saved_and_readable(monkeypatch, tmp_path):
    _use_tmp(monkeypatch, tmp_path)
    r = client.post("/documents", files={"file": ("sow.docx", _docx_bytes())})
    assert r.status_code == 201
    got = client.get(f"/documents/{r.json()['id']}")
    assert got.status_code == 200 and got.json()["original_filename"] == "sow.docx"
    assert client.get("/documents/00000000-0000-0000-0000-000000000000").status_code == 404