import uuid

import pymupdf
import pytest
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.models import Base, Document
from app.rag import tag_chapters
from app.rag.chapters import SHARED_PLATFORM, build_segments, segment_for_page
from app.rag.evaluate import EvalCase, run_case
from app.rag.evaluate_retrieval import format_rows, retrieval_rows
from app.rag.retriever import QueryFilters, RetrievedChunk
from app.rag.vector_store import Point, VectorStore, VectorStoreError

# shaped like the Veeam guide: shared chapters, then "Workloads" whose level-2 entries are platforms
TOC = [
    [1, "Planning and Preparation", 1],
    [1, "Workloads", 10],
    [2, "VMware vSphere", 11],
    [3, "Backup for VMware vSphere", 12],
    [4, "About Backup", 12],  # deeper than the breadcrumb: merged into its level-3 parent
    [2, "Universal Hypervisors", 20],
    [3, "Overview", 21],
    [1, "Platform-Independent Features", 30],
]


def test_segments_carry_chapter_platform_and_breadcrumb():
    segments = build_segments(TOC, page_count=40)
    by_page = {p: segment_for_page(segments, p) for p in (1, 9, 10, 11, 12, 19, 21, 29, 30, 40)}
    assert by_page[1].platform == SHARED_PLATFORM and by_page[1].chapter == "Planning and Preparation"
    assert by_page[10].platform == SHARED_PLATFORM and by_page[10].breadcrumb == "Workloads"  # the chapter's own intro
    assert by_page[11].platform == "VMware vSphere" and by_page[11].breadcrumb == "Workloads > VMware vSphere"
    assert by_page[12].breadcrumb == "Workloads > VMware vSphere > Backup for VMware vSphere"
    assert by_page[19].platform == "VMware vSphere"
    assert by_page[21].platform == "Universal Hypervisors" and by_page[21].breadcrumb.endswith("> Overview")
    assert by_page[29].platform == "Universal Hypervisors"
    assert by_page[30].platform == SHARED_PLATFORM and by_page[40].chapter == "Platform-Independent Features"


def test_segments_cover_every_page_from_the_first_bookmark_without_gaps_or_overlap():
    segments = build_segments(TOC, page_count=40)
    assert segments[0].start == 1 and segments[-1].end == 40
    assert all(a.end + 1 == b.start for a, b in zip(segments, segments[1:]))


def test_odd_bookmarks_do_not_break_anything():
    assert build_segments([], 10) == []                                                    # no bookmarks: nothing is tagged
    assert segment_for_page(build_segments([[1, "Late chapter", 5]], 10), 3) is None       # before the first bookmark
    backwards = build_segments([[1, "A", 5], [1, "B", 3], [1, "C", 8]], 10)               # B points backwards: ignored
    assert [s.chapter for s in backwards] == ["A", "C"]
    skipped_level = build_segments([[1, "Workloads", 1], [3, "Deep", 2]], 10)              # level 1 then 3
    assert skipped_level[-1].breadcrumb == "Workloads > Deep" and skipped_level[-1].platform == "Deep"
    outside = build_segments([[1, "A", 1], [1, "Ghost", 99]], 10)                          # page beyond the document
    assert [s.chapter for s in outside] == ["A"]


# ---------- the vector store ----------
@pytest.fixture
def store():
    s = VectorStore(QdrantClient(":memory:"), "scope_test")
    s.ensure_collection(2)
    pts = [("d1", page, [1.0, float(page) / 100]) for page in (5, 12, 25, 35)] + [("d2", 12, [1.0, 0.5])]
    s.upsert([Point(str(uuid.uuid4()), vec, {"document_id": doc, "page_number": page, "text": f"{doc}-{page}"})
              for doc, page, vec in pts])
    for seg in build_segments(TOC, page_count=40):
        s.tag_pages("d1", seg.start, seg.end, seg.payload())
    return s


def texts(hits):
    return sorted(h.payload["text"] for h in hits)


def test_tagging_touches_only_that_document_and_page_range(store):
    assert store.count_document_points("d1") == 4 and store.count_document_points("d1", tagged_only=True) == 4
    assert store.count_document_points("d2") == 1 and store.count_document_points("d2", tagged_only=True) == 0
    hits = store.search([1.0, 0.1], top_k=10, filters={"document_id": "d1", "platform": "VMware vSphere"})
    assert texts(hits) == ["d1-12", "d1-35", "d1-5"]  # pages 5 and 35 are shared, page 12 is VMware; Universal Hypervisors (25) is out


def test_a_platform_search_includes_shared_pages_and_never_other_platforms(store):
    assert texts(store.search([1.0, 0.1], top_k=10, filters={"platform": "Universal Hypervisors"})) == ["d1-25", "d1-35", "d1-5"]
    assert texts(store.search([1.0, 0.1], top_k=10, filters={"platform": "No such platform"})) == ["d1-35", "d1-5"]


def test_untagged_chunks_never_match_a_platform_filter_but_still_appear_without_one(store):
    assert "d2-12" not in texts(store.search([1.0, 0.1], top_k=10, filters={"platform": "VMware vSphere"}))
    assert "d2-12" in texts(store.search([1.0, 0.1], top_k=10))


def test_tagging_is_repeatable(store):
    seg = build_segments(TOC, 40)[2]
    store.tag_pages("d1", seg.start, seg.end, seg.payload())
    assert store.count_document_points("d1", tagged_only=True) == 4


def test_query_filters_accept_a_platform():
    assert QueryFilters(platform=" VMware vSphere ").as_dict() == {"platform": "VMware vSphere"}


# ---------- the tagging command ----------
@pytest.fixture
def env(tmp_path, monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    store = VectorStore(QdrantClient(":memory:"), "cli_scope")
    monkeypatch.setattr(tag_chapters, "SessionLocal", Session)
    monkeypatch.setattr(tag_chapters, "get_store", lambda: store)
    path = tmp_path / "g.pdf"
    pdf = pymupdf.open()
    for n in range(40):
        pdf.new_page().insert_text((72, 72), f"page {n + 1}")
    pdf.set_toc(TOC)
    pdf.save(path)
    pdf.close()
    doc = Document(id=uuid.uuid4(), original_filename="g.pdf", kind="pdf", size_bytes=1, sha256="x" * 64,
                   characters_extracted=1, needs_ocr=False, stored_path=str(path), text_path=str(path))
    doc_id = str(doc.id)
    with Session() as db:
        db.add(doc)
        db.commit()
    store.ensure_collection(2)
    store.upsert([Point(str(uuid.uuid4()), [1.0, 0.1], {"document_id": doc_id, "page_number": p, "text": str(p)})
                  for p in (3, 12, 25, 33)])
    return doc_id, store


def test_dry_run_shows_the_plan_and_writes_nothing(env, capsys):
    doc_id, store = env
    assert tag_chapters.main([doc_id, "--pages", "12", "25"]) == 0
    out = capsys.readouterr().out
    assert "VMware vSphere" in out and "Universal Hypervisors" in out and "Dry run" in out
    assert "page 12: VMware vSphere | Workloads > VMware vSphere > Backup for VMware vSphere" in out
    assert store.count_document_points(doc_id, tagged_only=True) == 0


def test_apply_tags_every_chunk_and_reports_the_count(env, capsys):
    doc_id, store = env
    assert tag_chapters.main([doc_id, "--apply"]) == 0
    assert "Done: 4 of 4 chunks" in capsys.readouterr().out
    assert texts(store.search([1.0, 0.1], top_k=10, filters={"platform": "VMware vSphere"})) == ["12", "3", "33"]


def test_unknown_document_non_pdf_and_empty_index_are_clear_errors(env, capsys):
    doc_id, store = env
    assert tag_chapters.main([str(uuid.uuid4())]) == 2 and "not found" in capsys.readouterr().out
    store.delete_document(doc_id)
    assert tag_chapters.main([doc_id, "--apply"]) == 1 and "Index it first" in capsys.readouterr().out


# ---------- the evaluators use the platform of a question ----------
def chunk(page=1):
    return RetrievedChunk(score=0.8, text="t", source_reference="g.pdf, p. 1", document_id="d", document_name="g.pdf",
                          page_number=page, section_heading=None, oem=None, product_name=None, product_version=None,
                          operating_system=None, document_version=None, chunk_id=f"d:{page}")


class Recorder:
    def __init__(self):
        self.calls = []

    def retrieve(self, question, **kwargs):
        self.calls.append(kwargs)
        return [chunk(7)]


def test_a_question_with_a_platform_is_searched_inside_that_platform():
    cases = [EvalCase(id="A", type="answerable", question="q?", expected_pages=[7], platform="VMware vSphere"),
             EvalCase(id="B", type="answerable", question="q2?", expected_pages=[7])]
    scoped = Recorder()
    rows = retrieval_rows(cases, scoped, depth=5)
    assert scoped.calls[0]["filters"] == {"platform": "VMware vSphere"} and "filters" not in scoped.calls[1]
    assert rows[0]["platform"] == "VMware vSphere" and rows[1]["platform"] is None
    assert "[VMware vSphere]" in format_rows(rows, 5)
    plain = Recorder()
    retrieval_rows(cases, plain, depth=5, use_platform=False)
    assert all("filters" not in call for call in plain.calls)


def test_the_full_evaluation_also_scopes_by_platform():
    class Refuses:
        model_name = "fake"

        def complete(self, system, user):
            return '{"found": false, "answer": "", "citations": []}'

    recorder = Recorder()
    run_case(EvalCase(id="A", type="answerable", question="q?", expected_pages=[7], platform="Microsoft Azure"),
             recorder, Refuses())
    assert recorder.calls == [{"filters": {"platform": "Microsoft Azure"}}]