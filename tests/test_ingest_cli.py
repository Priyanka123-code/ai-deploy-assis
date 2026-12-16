import uuid

import pymupdf
import pytest
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.models import Base, Document
from app.rag import ingest_cli
from app.rag.embeddings import HashingEmbedder
from app.rag.vector_store import VectorStore


@pytest.fixture
def env(tmp_path, monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    store = VectorStore(QdrantClient(":memory:"), "cli_test")
    monkeypatch.setattr(ingest_cli, "SessionLocal", Session)
    monkeypatch.setattr(ingest_cli, "get_embedder", lambda: HashingEmbedder())
    monkeypatch.setattr(ingest_cli, "get_store", lambda: store)

    path = tmp_path / "g.pdf"
    pdf = pymupdf.open()
    for n in range(3):
        pdf.new_page().insert_textbox(pymupdf.Rect(40, 40, 560, 800), f"Backup proxy page {n}. " * 150)
    pdf.save(path)
    pdf.close()
    doc = Document(id=uuid.uuid4(), original_filename="g.pdf", kind="pdf", size_bytes=path.stat().st_size, sha256="x" * 64,
                   characters_extracted=100, needs_ocr=False, stored_path=str(path), text_path=str(path))
    doc_id = doc.id  # read it before the session closes
    with Session() as db:
        db.add(doc)
        db.commit()
    return doc_id, store


def test_cli_indexes_then_resumes_for_free_and_fresh_replaces(env, capsys):
    doc_id, store = env
    assert ingest_cli.main([str(doc_id), "--pause", "0", "--batch", "2"]) == 0
    first = store.health()["points"]
    assert first > 2 and "Done" in capsys.readouterr().out
    assert ingest_cli.main([str(doc_id), "--pause", "0"]) == 0
    out = capsys.readouterr().out
    assert "0 chunks newly indexed" in out and store.health()["points"] == first
    assert ingest_cli.main([str(doc_id), "--pause", "0", "--fresh"]) == 0
    assert store.health()["points"] == first


def test_cli_reports_unknown_document_and_bad_page_range(env, capsys):
    doc_id, _ = env
    assert ingest_cli.main([str(uuid.uuid4())]) == 2
    assert "not found" in capsys.readouterr().out
    assert ingest_cli.main([str(doc_id), "--from-page", "99", "--pause", "0"]) == 1
    assert "Stopped" in capsys.readouterr().out