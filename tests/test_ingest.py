import uuid

import pymupdf
import pytest
from qdrant_client import QdrantClient

from app.database.models import Document
from app.rag.embeddings import EmbeddingError, HashingEmbedder
from app.rag.ingest import IngestError, ingest_document
from app.rag.vector_store import VectorStore , VectorStoreError

PAGES = [
    "Backup proxy installation steps and requirements. " * 30,
    "Linux repository immutability configuration and hardened settings. " * 30,
    "Backup job schedule and retention settings for restore points. " * 30,
]


@pytest.fixture
def store():
    return VectorStore(QdrantClient(":memory:"), "test_docs")


def make_doc(tmp_path, **over):
    path = tmp_path / "guide.pdf"
    pdf = pymupdf.open()
    for text in PAGES:
        pdf.new_page().insert_textbox(pymupdf.Rect(40, 40, 560, 800), text, fontsize=10)
    pdf.set_toc([[1, "Proxy", 1], [1, "Repository", 2], [1, "Jobs", 3]])
    pdf.save(path)
    pdf.close()
    values = dict(id=uuid.uuid4(), original_filename="guide.pdf", kind="pdf", needs_ocr=False,
                  stored_path=str(path), document_type="manual", oem="Veeam",
                  product_name="Veeam Backup & Replication", product_version="13.1.1.18",
                  operating_system=None, document_version=None)
    values.update(over)
    return Document(**values)


def test_ingest_stores_chunks_with_metadata_and_text(tmp_path, store):
    doc = make_doc(tmp_path)
    result = ingest_document(doc, HashingEmbedder(), store)
    assert result.chunks_indexed == store.health()["points"] > 3
    hit = store.search(HashingEmbedder().embed_query("hardened repository immutability"), top_k=1)[0]
    p = hit.payload
    assert p["page_number"] == 2 and p["section_heading"] == "Repository"
    assert p["oem"] == "Veeam" and p["product_version"] == "13.1.1.18" and p["operating_system"] is None
    assert "immutability" in p["text"] and p["embedding_model"] == "hashing-offline"
    assert p["source_reference"] == 'guide.pdf (version 13.1.1.18), p. 2, section "Repository"'


def test_reingesting_does_not_duplicate(tmp_path, store):
    doc = make_doc(tmp_path)
    first = ingest_document(doc, HashingEmbedder(), store)
    second = ingest_document(doc, HashingEmbedder(), store)
    assert first.chunks_indexed == second.chunks_indexed == store.health()["points"]


def test_page_range_indexes_only_those_pages_and_replaces_old_points(tmp_path, store):
    doc = make_doc(tmp_path)
    full = ingest_document(doc, HashingEmbedder(), store).chunks_indexed
    part = ingest_document(doc, HashingEmbedder(), store, page_from=2, page_to=2).chunks_indexed
    assert 0 < part < full and store.health()["points"] == part
    pages = {h.payload["page_number"] for h in store.search(HashingEmbedder().embed_query("backup"), top_k=50)}
    assert pages == {2}


def test_bad_documents_are_refused(tmp_path, store):
    with pytest.raises(IngestError, match="PDF and DOCX"):
        ingest_document(make_doc(tmp_path, kind="xlsx"), HashingEmbedder(), store)
    with pytest.raises(IngestError, match="OCR"):
        ingest_document(make_doc(tmp_path, needs_ocr=True), HashingEmbedder(), store)
    with pytest.raises(IngestError) as missing:
        ingest_document(make_doc(tmp_path, stored_path=str(tmp_path / "nope.pdf")), HashingEmbedder(), store)
    assert missing.value.status == 410
    with pytest.raises(IngestError, match="page range"):
        ingest_document(make_doc(tmp_path), HashingEmbedder(), store, page_from=50)


def test_embedding_failure_leaves_existing_points_untouched(tmp_path, store):
    doc = make_doc(tmp_path)
    before = ingest_document(doc, HashingEmbedder(), store).chunks_indexed

    class Failing(HashingEmbedder):
        def embed_documents(self, texts):
            raise EmbeddingError("quota")

    with pytest.raises(EmbeddingError):
        ingest_document(doc, Failing(), store)
    assert store.health()["points"] == before


def test_switching_embedder_size_is_refused_not_mixed(tmp_path, store):
    doc = make_doc(tmp_path)
    ingest_document(doc, HashingEmbedder(dimension=64), store)
    from app.rag.vector_store import VectorStoreError
    with pytest.raises(VectorStoreError, match="cannot be mixed"):
        ingest_document(doc, HashingEmbedder(dimension=128), store)


# ---------- resume mode (big documents) ----------
class CountingEmbedder(HashingEmbedder):
    def __init__(self):
        super().__init__()
        self.embedded = 0

    def embed_documents(self, texts):
        self.embedded += len(texts)
        return super().embed_documents(texts)


def test_resume_skips_stored_chunks_and_page_ranges_add_up(tmp_path, store):
    doc = make_doc(tmp_path)
    full = ingest_document(doc, HashingEmbedder(), store).chunks_indexed
    store.delete_document(str(doc.id))
    e = CountingEmbedder()
    first = ingest_document(doc, e, store, page_from=1, page_to=1, resume=True)
    second = ingest_document(doc, e, store, page_from=2, page_to=3, resume=True)
    assert first.chunks_skipped == 0 and second.chunks_skipped == 0
    assert store.health()["points"] == full and e.embedded == full  # nothing was replaced or embedded twice
    again = ingest_document(doc, e, store, resume=True)
    assert again.chunks_indexed == 0 and again.chunks_skipped == full and e.embedded == full  # free re-run


def test_a_failure_part_way_can_be_continued(tmp_path, store):
    doc = make_doc(tmp_path)

    class FailsOnSecondBatch(HashingEmbedder):
        calls = 0

        def embed_documents(self, texts):
            FailsOnSecondBatch.calls += 1
            if FailsOnSecondBatch.calls == 2:
                raise EmbeddingError("rate limited")
            return super().embed_documents(texts)

    with pytest.raises(EmbeddingError):
        ingest_document(doc, FailsOnSecondBatch(), store, resume=True, batch_size=4)
    stored = store.health()["points"]
    assert stored == 4  # the first batch is kept
    finished = ingest_document(doc, HashingEmbedder(), store, resume=True, batch_size=4)
    assert finished.chunks_skipped == 4 and store.health()["points"] == stored + finished.chunks_indexed
    assert store.health()["points"] == ingest_document(doc, HashingEmbedder(), store).chunks_indexed


def test_progress_is_reported_per_batch(tmp_path, store):
    seen = []
    ingest_document(make_doc(tmp_path), HashingEmbedder(), store, batch_size=5, progress=lambda *a: seen.append(a))
    assert seen[-1][0] == seen[-1][1] and [s[0] for s in seen] == sorted(s[0] for s in seen) and len(seen) >= 2
    with pytest.raises(ValueError):
        ingest_document(make_doc(tmp_path), HashingEmbedder(), store, batch_size=0)




# ---------- embedding profile and chunk cache ----------
class OtherModelEmbedder(HashingEmbedder):
    def __init__(self):
        super().__init__()
        self.profile = "ollama|some-other-model|64|nomic-prefixes-v1"  # same vector size, different model


def test_a_different_embedding_model_is_refused_before_any_work(tmp_path, store):
    doc = make_doc(tmp_path)
    ingest_document(doc, HashingEmbedder(), store)
    before = store.health()["points"]
    calls = []

    class Spy(OtherModelEmbedder):
        def embed_documents(self, texts):
            calls.append(len(texts))
            return super().embed_documents(texts)

    with pytest.raises(VectorStoreError, match="cannot be mixed"):
        ingest_document(doc, Spy(), store, resume=True)
    assert calls == [] and store.health()["points"] == before


def test_points_record_the_embedding_profile(tmp_path, store):
    ingest_document(make_doc(tmp_path), HashingEmbedder(), store)
    assert store.health()["embedding_profile"] == HashingEmbedder().profile


def test_restart_reuses_the_saved_chunks_instead_of_reading_the_pdf_again(tmp_path, store, monkeypatch):
    from app.rag import ingest as ingest_module

    doc = make_doc(tmp_path)
    reads = []
    real = ingest_module.extract_pages
    monkeypatch.setattr(ingest_module, "extract_pages", lambda path: reads.append(path) or real(path))
    first = ingest_document(doc, HashingEmbedder(), store, page_from=1, page_to=1, resume=True)
    second = ingest_document(doc, HashingEmbedder(), store, page_from=2, page_to=3, resume=True)
    assert len(reads) == 1  # the PDF was read once
    full = ingest_document(doc, HashingEmbedder(), store, resume=True)
    assert len(reads) == 1 and full.chunks_skipped == first.chunks_indexed + second.chunks_indexed
    assert store.health()["points"] == first.chunks_indexed + second.chunks_indexed


def test_chunk_cache_is_rebuilt_when_settings_change_and_ids_stay_stable(tmp_path, store, monkeypatch):
    from app.rag import ingest as ingest_module

    doc = make_doc(tmp_path)
    reads = []
    real = ingest_module.extract_pages
    monkeypatch.setattr(ingest_module, "extract_pages", lambda path: reads.append(path) or real(path))
    ingest_document(doc, HashingEmbedder(), store)
    ids_before = {r.id for r in store._client.scroll("test_docs", limit=1000, with_payload=False)[0]}
    ingest_document(doc, HashingEmbedder(), store, chunk_size=500, chunk_overlap=50)  # different settings
    assert len(reads) == 2
    store.delete_document(str(doc.id))
    ingest_document(doc, HashingEmbedder(), store)  # back to the defaults: same ids as the first run
    assert {r.id for r in store._client.scroll("test_docs", limit=1000, with_payload=False)[0]} == ids_before


def test_a_damaged_chunk_cache_is_rebuilt(tmp_path, store):
    doc = make_doc(tmp_path)
    ingest_document(doc, HashingEmbedder(), store)
    cache = tmp_path / "guide.pdf.chunks.json"
    assert cache.exists()
    cache.write_text("{broken", encoding="utf-8")
    again = ingest_document(doc, HashingEmbedder(), store, resume=True)
    assert again.chunks_indexed == 0 and again.chunks_skipped > 0