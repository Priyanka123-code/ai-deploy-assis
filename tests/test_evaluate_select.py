import pytest

from app.llm.gemini import GeminiClient
from app.rag.evaluate import EvalCase, select_cases, split_ids

CASES = [EvalCase(id=f"Q{i:02d}", type="unrelated", question="q") for i in range(1, 6)]


def ids(cases):
    return [c.id for c in cases]


def test_only_keeps_the_listed_questions_in_file_order():
    assert ids(select_cases(CASES, only=["Q04", "Q02"])) == ["Q02", "Q04"]


def test_skip_drops_the_listed_questions_so_the_rest_can_run_on_another_day():
    assert ids(select_cases(CASES, skip=["Q01", "Q02"])) == ["Q03", "Q04", "Q05"]


def test_no_options_keeps_everything():
    assert ids(select_cases(CASES)) == ids(CASES)


def test_unknown_ids_and_empty_selection_are_errors_not_silent():
    with pytest.raises(ValueError, match="unknown question id.*Q99"):
        select_cases(CASES, only=["Q01", "Q99"])
    with pytest.raises(ValueError, match="unknown question id.*Q77"):
        select_cases(CASES, skip=["Q77"])
    with pytest.raises(ValueError, match="no questions left"):
        select_cases(CASES, only=["Q01"], skip=["Q01"])


def test_split_ids_handles_spaces_and_empty_input():
    assert split_ids("Q01, Q02 ,,Q03") == ["Q01", "Q02", "Q03"]
    assert split_ids("") is None and split_ids(None) is None


def test_retries_can_be_lowered_on_a_ready_client():
    client = GeminiClient("k", "m", client=object())
    assert client.max_retries == 1
    client.max_retries = 0
    assert client.max_retries == 0