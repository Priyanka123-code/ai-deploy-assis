from app.rag.evaluate import EvalCase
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