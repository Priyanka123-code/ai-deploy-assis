import json
from pathlib import Path

import pytest

from app.llm.base import LLMError
from app.rag.answer import NOT_FOUND, Answer, SourceUsed
from app.rag.evaluate import (EvalCase, format_report, hit_rank, load_cases, run_all, run_case,
                              score_case, summarize)
from app.rag.retriever import RetrievedChunk


def chunk(section, score=0.75, page=1):
    return RetrievedChunk(score=score, text="t", source_reference="g.pdf, p. 1", document_id="d", document_name="g.pdf",
                          page_number=page, section_heading=section, oem=None, product_name=None, product_version=None,
                          operating_system=None, document_version=None, chunk_id="d:0")


def source(verified=True):
    return SourceUsed(number=1, source_reference="g.pdf, p. 1", document_name="g.pdf", page_number=1,
                      section_heading="S", score=0.7, quote="q", quote_verified=verified)


def found(text="Open the Jobs area and set retention.", verified=True):
    return Answer(found=True, answer=text, sources=[source(verified)])


NOT_THERE = Answer(found=False, answer=NOT_FOUND)
ANSWERABLE = EvalCase(id="A", type="answerable", question="how?", expected_sections=["6. Job"],
                      must_contain=["jobs area", "RETENTION"])


def test_good_answerable_case_passes():
    r = score_case(ANSWERABLE, [chunk("6. Job"), chunk("other")], found())
    assert r.passed and r.retrieval_hit and r.keywords_ok and r.grounded_ok and r.top_score == 0.75


def test_wrong_section_missing_keyword_unverified_quote_or_not_found_all_fail():
    assert not score_case(ANSWERABLE, [chunk("other")], found()).passed                      # retrieval missed
    assert not score_case(ANSWERABLE, [chunk("6. Job")], found("Something else")).passed     # keywords missing
    assert not score_case(ANSWERABLE, [chunk("6. Job")], found(verified=False)).passed       # quote not verified
    r = score_case(ANSWERABLE, [chunk("6. Job")], NOT_THERE)                                  # wrongly not found
    assert not r.passed and not r.found_ok


def test_unanswerable_cases_must_be_not_found_with_no_sources():
    case = EvalCase(id="U", type="not_in_document", question="ports?")
    assert score_case(case, [chunk("x")], NOT_THERE).passed
    assert score_case(case, [], NOT_THERE).passed                                             # nothing retrieved at all
    invented = score_case(case, [chunk("x")], found("Port 9392"))
    assert not invented.passed and not invented.found_ok


def test_expected_pages_count_as_a_retrieval_hit():
    case = EvalCase(id="P", type="answerable", question="q", expected_pages=[7])
    assert hit_rank(case, [chunk("X", page=1), chunk("Y", page=7)]) == 2
    assert hit_rank(case, [chunk("X", page=1)]) is None
    by_section = EvalCase(id="S", type="answerable", question="q", expected_sections=["x"])
    assert hit_rank(by_section, [chunk("X")]) == 1  # section titles match ignoring case


def test_answerable_question_without_a_page_or_section_is_rejected():
    with pytest.raises(ValueError, match="expected_pages or expected_sections"):
        EvalCase(id="Q08", type="answerable", question="where?")
    EvalCase(id="U", type="unrelated", question="capital of France?")  # others need no location


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, question):
        return self.chunks


class FakeLLM:
    model_name = "fake"

    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.calls = reply, error, 0

    def complete(self, system, user):
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply


def test_run_case_scores_a_full_pipeline_and_records_errors():
    reply = json.dumps({"found": True, "answer": "Open the Jobs area. Set retention.",
                        "citations": [{"chunk": 1, "quote": "t"}]})
    good = run_case(ANSWERABLE, FakeRetriever([chunk("6. Job")]), FakeLLM(reply))
    assert good.passed
    broken = run_case(ANSWERABLE, FakeRetriever([chunk("6. Job")]), FakeLLM(error=LLMError("ServerError (HTTP 503)")))
    assert not broken.passed and "503" in broken.error
    garbage = run_case(ANSWERABLE, FakeRetriever([chunk("6. Job")]), FakeLLM("nope"))
    assert not garbage.passed and "AnswerError" in garbage.error


def test_run_all_pauses_between_questions_and_stops_after_repeated_errors():
    cases = [EvalCase(id=f"U{i}", type="unrelated", question="cake?") for i in range(6)]
    pauses = []
    llm = FakeLLM(error=LLMError("quota"))
    results = run_all(cases, FakeRetriever([chunk("x")]), llm, pause=13.0, sleep=pauses.append)
    assert len(results) == 3 and llm.calls == 3          # stopped after 3 errors in a row, 3 requests left unused
    ok = json.dumps({"found": False, "answer": "", "citations": []})
    pauses.clear()
    results = run_all(cases[:2], FakeRetriever([chunk("x")]), FakeLLM(ok), pause=13.0, sleep=pauses.append)
    assert [r.passed for r in results] == [True, True] and pauses == [13.0, 13.0]


def test_summary_and_report():
    unans = EvalCase(id="U", type="unrelated", question="capital of France?")
    results = [score_case(ANSWERABLE, [chunk("6. Job")], found()), score_case(unans, [], NOT_THERE),
               score_case(ANSWERABLE, [chunk("other")], found())]
    s = summarize(results)
    assert s["passed"] == "2/3" and s["retrieval_hit_answerable"] == "1/2"
    assert s["correctly_not_found"] == "1/1" and s["quotes_verified_when_found"] == "2/2"
    report = format_report(results)
    assert "FAIL" in report and "retrieval_hit=False" in report and "passed: 2/3" in report


def test_the_real_question_file_is_valid():
    path = Path(__file__).resolve().parent.parent / "evaluation" / "veeam_questions.json"
    cases = load_cases(path)  # raises if an id repeats or an answerable question has no page
    assert cases and {c.type for c in cases} <= {"answerable", "not_in_document", "unrelated"}
    assert all(c.expected_pages for c in cases if c.type == "answerable")


def test_verified_ground_truth_locations_for_four_questions():
    path = Path(__file__).resolve().parent.parent / "evaluation" / "veeam_questions.json"
    cases = {c.id: c for c in load_cases(path)}
    assert cases["Q01"].expected_pages == [32, 33]
    assert "36" not in cases["Q01"].expected_pages
    assert cases["Q01"].expected_sections == ["Guest OS File Restore"]
    assert cases["Q12"].expected_pages == [3247, 3248]
    assert cases["Q12"].expected_sections == ["How Replication Works"]
    assert cases["Q12"].platform == "Microsoft Hyper-V"
    assert cases["Q14"].expected_pages == list(range(6824, 6832))
    assert cases["Q14"].expected_sections == ["Restoring Entire Bucket or Container Using Console"]
    assert cases["Q14"].platform == "Unstructured Data"
    assert cases["Q15"].expected_pages == [7144, 7145]
    assert cases["Q15"].expected_sections == ["Installing Veeam Plug-In for SAP on Oracle"]
    assert cases["Q15"].platform == "Databases and Enterprise Applications"


def test_the_result_keeps_the_models_warning_and_notes():
    from app.rag.answer import Answer
    case = EvalCase(id="W", type="answerable", question="q?", expected_pages=[1])
    answer = Answer(found=False, answer="x", warning="1 citation(s) could not be matched", notes="TAR.GZ steps are cut off")
    result = score_case(case, [], answer)
    assert result.warning == "1 citation(s) could not be matched" and result.notes == "TAR.GZ steps are cut off"