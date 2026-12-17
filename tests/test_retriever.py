import uuid

import pymupdf
import pytest
from qdrant_client import QdrantClient

from app.database.models import Document
from app.rag.embeddings import HashingEmbedder
from app.rag.ingest import ingest_document
from app.rag.retriever import QueryFilters, Retriever
from app.rag.vector_store import VectorStore

PAGES = [
    "Backup proxy installation steps. The proxy needs port 2500 open to repositories. " * 8,
    "Linux hardened repository immutability setting and retention days for backups. " * 8,
    "Tomato soup recipe with basil and garlic, simmer for twenty minutes. " * 8,
]


@pytest.fixture
def store():
    return VectorStore(QdrantClient(":memory:"), "retr_test")


def make_doc(tmp_path, name, **over):
    path = tmp_path / name
    pdf = pymupdf.open()
    for text in PAGES:
        pdf.new_page().insert_textbox(pymupdf.Rect(40, 40, 560, 800), text, fontsize=10)
    pdf.set_toc([[1, "Proxy", 1], [1, "Repository", 2], [1, "Other", 3]])
    pdf.save(path)
    pdf.close()
    values = dict(id=uuid.uuid4(), original_filename=name, kind="pdf", needs_ocr=False, stored_path=str(path),
                  document_type="manual", oem="Veeam", product_name="VBR", product_version="13",
                  operating_system=None, document_version=None)
    values.update(over)
    return Document(**values)


@pytest.fixture
def indexed(tmp_path, store):
    e = HashingEmbedder()
    a = make_doc(tmp_path, "veeam.pdf")
    b = make_doc(tmp_path, "other.pdf", oem="OtherVendor", product_version="9")
    ingest_document(a, e, store)
    ingest_document(b, e, store)
    return Retriever(store, e), a, b


def test_best_match_first_with_citation_fields(indexed):
    r, a, _ = indexed
    results = r.retrieve("which port does the backup proxy need open", top_k=3)
    top = results[0]
    assert top.page_number == 1 and top.section_heading == "Proxy"
    assert "2500" in top.text and top.score >= results[1].score
    assert top.source_reference.startswith("veeam.pdf") or top.source_reference.startswith("other.pdf")
    assert top.oem in ("Veeam", "OtherVendor") and top.chunk_id


def test_filters_restrict_the_search(indexed):
    r, a, b = indexed
    only_other = r.retrieve("backup proxy port", filters=QueryFilters(oem="OtherVendor"), top_k=20)
    assert only_other and {c.oem for c in only_other} == {"OtherVendor"}
    one_doc = r.retrieve("backup proxy port", filters={"document_id": str(a.id)}, top_k=20)
    assert {c.document_id for c in one_doc} == {str(a.id)}
    assert r.retrieve("backup proxy port", filters=QueryFilters(oem="Nobody")) == []
    combo = r.retrieve("backup", filters=QueryFilters(oem="Veeam", product_version="9"))
    assert combo == []  # both must match


def test_blank_filter_values_are_ignored(indexed):
    r, _, _ = indexed
    assert QueryFilters(oem="  ", product_name="").as_dict() == {}
    assert len(r.retrieve("backup", filters=QueryFilters(oem=" "), top_k=20)) > 2


def test_min_score_drops_weak_matches(indexed):
    r, _, _ = indexed
    loose = r.retrieve("hardened repository immutability", top_k=20)
    strict = r.retrieve("hardened repository immutability", top_k=20, min_score=0.5)
    assert 0 < len(strict) < len(loose)
    assert all(c.score >= 0.5 for c in strict)
    assert r.retrieve("zzzz qqqq xxxx", top_k=20, min_score=0.9) == []


def test_empty_collection_returns_nothing(store):
    assert Retriever(store, HashingEmbedder()).retrieve("anything at all") == []


def test_bad_questions_and_top_k_are_refused(indexed):
    r, _, _ = indexed
    for bad in ("", "   ", "x" * 1001):
        with pytest.raises(ValueError):
            r.retrieve(bad)
    for bad_k in (0, 21, -1):
        with pytest.raises(ValueError, match="top_k"):
            r.retrieve("valid question", top_k=bad_k)


def test_results_serialize_to_plain_dicts(indexed):
    r, _, _ = indexed
    d = r.retrieve("backup proxy port", top_k=1)[0].to_dict()
    assert set(d) >= {"score", "text", "source_reference", "page_number", "section_heading", "oem", "chunk_id"}