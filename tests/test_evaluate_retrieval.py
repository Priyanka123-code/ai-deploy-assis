from app.rag.evaluate import EvalCase, normalize_section_name, page_coverage, section_coverage
from app.rag.evaluate_retrieval import format_rows, retrieval_rows, summarize_ranks
from app.rag.retriever import RetrievedChunk


def chunk(page, score):
    return RetrievedChunk(score=score, text="t", source_reference=f"g.pdf, p. {page}", document_id="d", document_name="g.pdf",
                          page_number=page, section_heading=None, oem=None, product_name=None, product_version=None,
                          operating_system=None, document_version=None, chunk_id=f"d:{page}")


class StubRetriever:
    def __init__(self, by_question):
        self.by_question, self.calls = by_question, []

    def retrieve(self, question, top_k=None, min_score=None, **kwargs):
        self.calls.append((top_k, min_score))
        return self.by_question[question]


CASES = [
    EvalCase(id="A", type="answerable", question="first?", expected_pages=[10]),
    EvalCase(id="B", type="answerable", question="buried?", expected_pages=[30]),
    EvalCase(id="C", type="answerable", question="missing?", expected_pages=[99]),
    EvalCase(id="U", type="unrelated", question="cake?"),
]
BY_QUESTION = {
    "first?": [chunk(10, 0.90), chunk(11, 0.80)],
    "buried?": [chunk(1, 0.85), chunk(2, 0.84), chunk(30, 0.80)],
    "missing?": [chunk(1, 0.70), chunk(2, 0.69)],
    "cake?": [chunk(5, 0.61)],
}


def test_rows_report_the_rank_of_the_expected_page_and_search_unfiltered_and_deep():
    stub = StubRetriever(BY_QUESTION)
    rows = retrieval_rows(CASES, stub, depth=20)
    assert [r["rank"] for r in rows] == [1, 3, None, None]
    assert rows[1]["hit_score"] == 0.80 and rows[1]["top_score"] == 0.85 and rows[1]["top_pages"] == [1, 2, 30]
    assert stub.calls == [(20, 0.0)] * 4  # full depth, no score threshold


def test_summary_has_hit_at_k_mrr_and_the_threshold_evidence():
    s = summarize_ranks(retrieval_rows(CASES, StubRetriever(BY_QUESTION), depth=20))
    assert s["answerable_checked"] == 3 and s["hit@1"] == "1/3" and s["hit@3"] == "2/3" and s["hit@20"] == "2/3"
    assert s["mrr"] == round((1 + 1 / 3) / 3, 3)
    assert s["lowest_top5_hit_score"] == 0.80 and s["highest_unrelated_top_score"] == 0.61


def test_errors_are_reported_per_question_and_excluded_from_the_summary():
    from app.rag.embeddings import EmbeddingError

    class Broken:
        def retrieve(self, question, top_k=None, min_score=None):
            raise EmbeddingError("Ollama is not running")

    rows = retrieval_rows(CASES[:1], Broken(), depth=5)
    assert "EmbeddingError" in rows[0]["error"]
    assert summarize_ranks(rows)["errors"] == 1 and summarize_ranks(rows)["answerable_checked"] == 0
    assert "ERROR" in format_rows(rows, 5)


def test_report_shows_not_found_within_depth_and_the_summary_lines():
    report = format_rows(retrieval_rows(CASES, StubRetriever(BY_QUESTION), depth=20), 20)
    assert ">20" in report and "hit@5: 2/3" in report and "mrr:" in report


def test_top_chunks_include_actual_diagnostic_metadata_and_missing_values():
    missing = RetrievedChunk(
        score=0.5, text="t", source_reference="", document_id=None, document_name=None,
        page_number=None, section_heading=None, oem=None, product_name=None,
        product_version=None, operating_system=None, document_version=None, chunk_id=None,
    )
    rows = retrieval_rows([CASES[0]], type("Retriever", (), {
        "retrieve": lambda self, *args, **kwargs: [missing]
    })(), depth=5)
    assert rows[0]["top_chunks"] == [{
        "rank": 1, "page_number": None, "section": None,
        "score": 0.5, "source_reference": "",
    }]


def test_page_coverage_all_some_none_duplicate_and_missing_metadata():
    all_chunks = [chunk(10, 0.9), chunk(11, 0.8), chunk(10, 0.7)]
    coverage, complete, retrieved, missing = page_coverage([10, 11], all_chunks, 5)
    assert coverage == 1.0 and complete and retrieved == [10, 11] and missing == []

    some_chunks = [chunk(10, 0.9), chunk(12, 0.8)]
    coverage, complete, retrieved, missing = page_coverage([10, 11], some_chunks, 5)
    assert coverage == 0.5 and not complete and retrieved == [10] and missing == [11]

    coverage, complete, retrieved, missing = page_coverage([10, 11], [chunk(12, 0.8)], 5)
    assert coverage == 0.0 and not complete and retrieved == [] and missing == [10, 11]

    missing_metadata = RetrievedChunk(
        score=0.5, text="t", source_reference="", document_id=None, document_name=None,
        page_number=None, section_heading=None, oem=None, product_name=None,
        product_version=None, operating_system=None, document_version=None, chunk_id=None,
    )
    coverage, complete, retrieved, missing = page_coverage([10], [missing_metadata], 5)
    assert coverage == 0.0 and not complete and retrieved == [] and missing == [10]


def test_section_coverage_normalization_multiple_chunks_and_empty_lists():
    def section_chunk(section):
        c = chunk(10, 0.8)
        c.section_heading = section
        return c

    chunks = [
        section_chunk("  How   Replication Works "),
        section_chunk("How Replication Works"),
        section_chunk("Snapshot Replica"),
    ]
    coverage, retrieved, missing, represented = section_coverage(
        ["How-Replication Works"], chunks, 5
    )
    assert normalize_section_name(" How - Replication   WORKS ") == "how replication works"
    assert coverage == 1.0
    assert retrieved == ["how replication works"]
    assert missing == []
    assert represented == ["how replication works", "snapshot replica"]

    coverage, retrieved, missing, represented = section_coverage([], chunks, 5)
    assert (coverage, retrieved, missing, represented) == (0.0, [], [], [])

    coverage, retrieved, missing, represented = section_coverage(
        ["How Replication Works"], [], 5
    )
    assert coverage == 0.0 and retrieved == [] and missing == ["how replication works"]


def test_multi_page_row_and_aggregate_metrics():
    class MultiRetriever:
        def retrieve(self, question, top_k=None, min_score=None, **kwargs):
            if question == "all":
                return [chunk(10, 0.9), chunk(10, 0.85), chunk(11, 0.8)]
            return [chunk(12, 0.9)]

    cases = [
        EvalCase(id="M", type="answerable", question="all", expected_pages=[10, 11],
                 expected_sections=["Procedure"]),
        EvalCase(id="N", type="answerable", question="none", expected_pages=[20, 21],
                 expected_sections=["Missing Section"]),
    ]
    rows = retrieval_rows(cases, MultiRetriever(), depth=5)
    assert rows[0]["retrieved_expected_pages"] == [10, 11]
    assert rows[0]["missing_expected_pages"] == []
    assert rows[0]["page_coverage_at_5"] == 1.0
    assert rows[0]["complete_page_coverage_at_5"] == 1
    assert rows[1]["page_coverage_at_5"] == 0.0
    assert rows[1]["missing_expected_pages"] == [20, 21]

    summary = summarize_ranks(rows)
    assert summary["page_coverage@5"] == 0.5
    assert summary["complete_page_coverage@5"] == 0.5