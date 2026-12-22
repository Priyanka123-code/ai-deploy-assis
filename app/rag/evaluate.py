"""Measure how well the RAG pipeline answers a fixed list of questions.

Run it against your real index (needs Qdrant, Ollama and the Gemini key in .env):
    python -m app.rag.evaluate evaluation/veeam_questions.json --out evaluation/results.json
Run only some questions (to spread them over several days of the free quota):
    python -m app.rag.evaluate evaluation/veeam_questions.json --only Q01,Q02,Q16
    python -m app.rag.evaluate evaluation/veeam_questions.json --skip Q01,Q02,Q16

For every question it does the whole pipeline: search the index, ask the LLM, then checks
  - did the search bring back a chunk from the right page (or section)?
  - did the answer say found / not found correctly?
  - does the answer contain the key words you listed?
  - is every quote the LLM gave really in the chunk it cited?
Each question costs one LLM request (free Gemini tier: 5 per minute, 20 per day per model).
"""
import argparse
import json
import sys
import time
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, Field, model_validator

from app.llm.base import LLMClient, LLMError
from app.rag.answer import Answer, AnswerError, generate_answer
from app.rag.embeddings import EmbeddingError
from app.rag.vector_store import VectorStoreError


class EvalCase(BaseModel):
    id: str
    question: str
    type: Literal["answerable", "not_in_document", "unrelated"]
    expected_pages: list[int] = Field(default_factory=list)  # answerable: PDF viewer page numbers where the answer lives
    expected_sections: list[str] = Field(default_factory=list)  # answerable: or section titles
    must_contain: list[str] = Field(default_factory=list)  # answerable: words the answer must include
    platform: str | None = None  # search only this platform (plus shared pages), as an engineer who knows the target would

    @model_validator(mode="after")
    def answerable_needs_a_location(self):
        # without a page or section the test could never pass, and would waste an LLM request
        if self.type == "answerable" and not (self.expected_pages or self.expected_sections):
            raise ValueError(f"{self.id}: an answerable question needs expected_pages or expected_sections")
        return self

    @property
    def expect_found(self) -> bool:
        return self.type == "answerable"


@dataclass
class CaseResult:
    id: str
    type: str
    question: str
    expect_found: bool
    found: bool | None = None
    chunks_retrieved: int = 0
    top_score: float | None = None
    retrieval_hit: bool | None = None  # answerable only
    found_ok: bool = False
    keywords_ok: bool | None = None  # answerable and found only
    grounded_ok: bool | None = None  # found only
    passed: bool = False
    pages_seen: list[int | None] = field(default_factory=list)
    answer: str | None = None  # the model's answer, kept so a person can read it (found answers only)
    sources: list[str] = field(default_factory=list)  # source references the answer cited
    warning: str | None = None  # e.g. citations the model gave that could not be matched to the chunk text
    notes: str | None = None  # what the model says is missing or uncertain
    error: str | None = None


def load_cases(path: Path) -> list[EvalCase]:
    cases = [EvalCase.model_validate(item) for item in json.loads(path.read_text(encoding="utf-8"))]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("question ids must be unique")
    return cases


def select_cases(cases: list[EvalCase], only: list[str] | None = None, skip: list[str] | None = None) -> list[EvalCase]:
    """Keep only the listed ids, or drop the listed ids. An id that does not exist is an error, not a silent no-op."""
    known = {c.id for c in cases}
    unknown = sorted((set(only or []) | set(skip or [])) - known)
    if unknown:
        raise ValueError(f"unknown question id(s): {', '.join(unknown)}")
    if only:
        cases = [c for c in cases if c.id in set(only)]
    if skip:
        cases = [c for c in cases if c.id not in set(skip)]
    if not cases:
        raise ValueError("no questions left to run")
    return cases


def split_ids(text: str | None) -> list[str] | None:
    return [part.strip() for part in text.split(",") if part.strip()] if text else None


def normalize_section_name(value: str | None) -> str:
    """Normalize section names for safe, consistent coverage comparison."""
    if not isinstance(value, str):
        return ""
    normalized = re.sub(r"[\s\-_/]+", " ", value.strip().casefold())
    normalized = re.sub(r"[^\w ]", "", normalized, flags=re.UNICODE)
    return " ".join(normalized.split())


def page_coverage(expected_pages: list[int], chunks: list, k: int) -> tuple[float, bool, list[int], list[int]]:
    """Return coverage, complete coverage, retrieved expected pages and missing expected pages."""
    valid_expected = sorted({page for page in expected_pages if isinstance(page, int)})
    if not valid_expected:
        return 0.0, False, [], []

    retrieved_pages = {
        chunk.page_number
        for chunk in chunks[:k]
        if isinstance(chunk.page_number, int)
    }
    retrieved_expected = [page for page in valid_expected if page in retrieved_pages]
    missing_expected = [page for page in valid_expected if page not in retrieved_pages]
    coverage = len(retrieved_expected) / len(valid_expected)
    return coverage, not missing_expected, retrieved_expected, missing_expected


def section_coverage(
    expected_sections: list[str],
    chunks: list,
    k: int,
) -> tuple[float, list[str], list[str], list[str]]:
    """Return coverage plus normalized retrieved and missing expected sections."""
    normalized_expected = sorted({
        normalize_section_name(section)
        for section in expected_sections
        if normalize_section_name(section)
    })
    if not normalized_expected:
        return 0.0, [], [], []

    retrieved_sections = {
        normalize_section_name(chunk.section_heading)
        for chunk in chunks[:k]
        if normalize_section_name(chunk.section_heading)
    }
    retrieved_expected = [section for section in normalized_expected if section in retrieved_sections]
    missing_expected = [section for section in normalized_expected if section not in retrieved_sections]
    coverage = len(retrieved_expected) / len(normalized_expected)
    return coverage, retrieved_expected, missing_expected, sorted(retrieved_sections)


def hit_rank(case: EvalCase, chunks: list) -> int | None:
    """1-based position of the first retrieved chunk that is on an expected page or in an expected section."""
    wanted = {normalize_section_name(s) for s in case.expected_sections if normalize_section_name(s)}
    pages = set(case.expected_pages)
    for position, c in enumerate(chunks, start=1):
        if c.page_number in pages or normalize_section_name(c.section_heading) in wanted:
            return position
    return None


def score_case(case: EvalCase, chunks: list, answer: Answer) -> CaseResult:
    """Pure scoring, no network. `chunks` are the RetrievedChunk list that was sent to the model."""
    result = CaseResult(id=case.id, type=case.type, question=case.question, expect_found=case.expect_found)
    result.found = answer.found
    result.chunks_retrieved = len(chunks)
    result.top_score = chunks[0].score if chunks else None
    result.pages_seen = [c.page_number for c in chunks]
    result.answer = answer.answer if answer.found else None
    result.sources = [src.source_reference for src in answer.sources]
    result.warning = answer.warning
    result.notes = answer.notes
    result.found_ok = answer.found == case.expect_found
    checks = [result.found_ok]

    if case.type == "answerable":
        result.retrieval_hit = hit_rank(case, chunks) is not None
        checks.append(result.retrieval_hit)
        if answer.found:
            text = answer.answer.casefold()
            result.keywords_ok = all(word.casefold() in text for word in case.must_contain)
            checks.append(result.keywords_ok)
    else:  # an answer that should not exist must come with no sources
        checks.append(not answer.sources)

    if answer.found:
        result.grounded_ok = bool(answer.sources) and all(s.quote_verified for s in answer.sources) and not answer.warning        
        checks.append(result.grounded_ok)
    result.passed = all(checks)
    return result


def run_case(case: EvalCase, retriever, llm: LLMClient) -> CaseResult:
    try:
        scope = {"filters": {"platform": case.platform}} if case.platform else {}
        chunks = retriever.retrieve(case.question, **scope)
        answer = generate_answer(case.question, chunks, llm)
    except (EmbeddingError, VectorStoreError, LLMError, AnswerError, ValueError) as exc:
        return CaseResult(id=case.id, type=case.type, question=case.question,
                          expect_found=case.expect_found, error=f"{type(exc).__name__}: {exc}")
    return score_case(case, chunks, answer)


def run_all(cases: list[EvalCase], retriever, llm: LLMClient, pause: float = 13.0,
            sleep: Callable[[float], None] = time.sleep, max_consecutive_errors: int = 3) -> list[CaseResult]:
    """Run every case. Stops early after several errors in a row (usually quota or a server outage),
    so the remaining daily requests are not wasted."""
    results: list[CaseResult] = []
    in_a_row = 0
    for case in cases:
        started = time.monotonic()
        result = run_case(case, retriever, llm)
        results.append(result)
        print(f"[{len(results)}/{len(cases)}] {result.id} {'ok' if result.passed else 'FAIL'} "
              f"({time.monotonic() - started:.0f}s)", flush=True)
        in_a_row = in_a_row + 1 if result.error else 0
        if in_a_row >= max_consecutive_errors:
            print(f"Stopping: {in_a_row} errors in a row (last: {result.error})")
            break
        sleep(pause)
    return results


def _rate(values: list[bool | None]) -> str:
    seen = [v for v in values if v is not None]
    return f"{sum(seen)}/{len(seen)}" if seen else "n/a"


def summarize(results: list[CaseResult]) -> dict:
    answerable = [r for r in results if r.expect_found]
    unanswerable = [r for r in results if not r.expect_found]
    return {
        "questions_run": len(results),
        "passed": f"{sum(r.passed for r in results)}/{len(results)}",
        "errors": sum(r.error is not None for r in results),
        "retrieval_hit_answerable": _rate([r.retrieval_hit for r in answerable]),
        "answered_correctly_answerable": _rate([r.passed for r in answerable]),
        "correctly_not_found": _rate([r.passed for r in unanswerable]),
        "quotes_verified_when_found": _rate([r.grounded_ok for r in results]),
    }


def format_report(results: list[CaseResult]) -> str:
    lines = [f"{'ID':<5}{'TYPE':<17}{'PASS':<6}{'FOUND':<7}{'HIT':<6}{'TOP':<8}QUESTION"]
    for r in results:
        hit = "-" if r.retrieval_hit is None else ("yes" if r.retrieval_hit else "NO")
        found = "-" if r.found is None else ("yes" if r.found else "no")
        top = "-" if r.top_score is None else f"{r.top_score:.3f}"
        lines.append(f"{r.id:<5}{r.type:<17}{'ok' if r.passed else 'FAIL':<6}{found:<7}{hit:<6}{top:<8}{r.question[:60]}")
        if not r.passed:
            why = r.error or (
                f"found={r.found} (expected {r.expect_found}); retrieval_hit={r.retrieval_hit}; "
                f"keywords_ok={r.keywords_ok}; grounded_ok={r.grounded_ok}; pages retrieved={r.pages_seen}"
            )
            lines.append(f"      -> {why}")
    lines.append("")
    lines += [f"{key}: {value}" for key, value in summarize(results).items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline on a question list")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--pause", type=float, default=13.0, help="seconds between questions (free Gemini tier: 5 per minute)")
    parser.add_argument("--only", help="comma-separated question ids to run, e.g. Q01,Q02")
    parser.add_argument("--skip", help="comma-separated question ids to leave out")
    parser.add_argument("--retries", type=int, default=0,
                        help="extra Gemini attempts after a failure (default 0: every failed attempt still uses daily quota)")
    parser.add_argument("--out", type=Path, help="also write the results as JSON to this file")
    args = parser.parse_args(argv)

    from app.core.config import get_settings
    from app.llm.factory import get_llm
    from app.rag.embeddings import get_embedder
    from app.rag.retriever import Retriever
    from app.rag.vector_store import get_store

    settings = get_settings()
    try:
        cases = select_cases(load_cases(args.dataset), split_ids(args.only), split_ids(args.skip))
        llm = get_llm()
        if hasattr(llm, "max_retries"):
            llm.max_retries = args.retries
        embedder = get_embedder()
    except Exception as exc:  # bad question file, missing API key (HTTPException), unsupported embedder
        print(f"Cannot start: {getattr(exc, 'detail', exc)}")
        return 2
    retriever = Retriever(get_store(), embedder, top_k=settings.retrieval_top_k, min_score=settings.retrieval_min_score,
                          neighbors=settings.retrieval_neighbors)

    print(f"model={llm.model_name} embedding={embedder.profile} top_k={settings.retrieval_top_k} "
          f"min_score={settings.retrieval_min_score} neighbors={settings.retrieval_neighbors} questions={len(cases)}\n")
    results = run_all(cases, retriever, llm, pause=args.pause)
    print(format_report(results))
    if args.out:
        args.out.write_text(
            json.dumps({"summary": summarize(results), "results": [asdict(r) for r in results]}, indent=2),
            encoding="utf-8",
        )
    return 0 if len(results) == len(cases) and all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())