"""Free retrieval check: no LLM, no Gemini quota. Needs only Qdrant and Ollama.

    python -m app.rag.evaluate_retrieval evaluation/veeam_questions.json
    python -m app.rag.evaluate_retrieval evaluation/veeam_questions.json --depth 20 --out evaluation/retrieval.json

For every answerable question it searches `depth` chunks deep and reports the rank of the first chunk that is
on one of the expected pages. A question with a "platform" in the question file is searched inside that platform
(plus the pages that apply to every platform), like an engineer who knows the target environment; use
--ignore-platform to search everything instead and compare. That shows whether the right page is missing, buried, or already near the top,
which is what decides how retrieval should be improved (bigger top_k, reranking, filters, ...).
Run it again after every retrieval change: the numbers are comparable and cost nothing.
"""
import argparse
import json
import sys
from pathlib import Path

from app.rag.embeddings import EmbeddingError
from app.rag.evaluate import (
    EvalCase,
    hit_rank,
    load_cases,
    page_coverage,
    section_coverage,
    select_cases,
    split_ids,
)
from app.rag.retriever import MAX_TOP_K
from app.rag.vector_store import VectorStoreError

CUTOFFS = (1, 3, 5, 10, 20)


def retrieval_rows(cases: list[EvalCase], retriever, depth: int, use_platform: bool = True) -> list[dict]:
    rows = []
    for case in cases:
        scope = {"filters": {"platform": case.platform}} if (use_platform and case.platform) else {}
        try:
            chunks = retriever.retrieve(case.question, top_k=depth, min_score=0.0, **scope)  # raw scores, nothing filtered out
        except (EmbeddingError, VectorStoreError, ValueError) as exc:
            rows.append({"id": case.id, "type": case.type, "question": case.question,
                         "platform": case.platform if scope else None, "error": f"{type(exc).__name__}: {exc}"})
            continue
        rank = hit_rank(case, chunks) if case.type == "answerable" else None
        page_at_5, complete_at_5, retrieved_pages, missing_pages = page_coverage(
            case.expected_pages, chunks, 5
        )
        section_at_5, retrieved_sections, missing_sections, represented_sections = section_coverage(
            case.expected_sections, chunks, 5
        )
        hit_at_k = {
            f"hit_at_{k}": bool(rank and rank <= k)
            for k in CUTOFFS
            if k <= depth
        }
        page_coverage_by_k = {}
        complete_page_coverage_by_k = {}
        section_coverage_by_k = {}
        for k in CUTOFFS:
            if k > depth:
                continue
            page_value, complete_value, _, _ = page_coverage(case.expected_pages, chunks, k)
            section_value, _, _, _ = section_coverage(case.expected_sections, chunks, k)
            page_coverage_by_k[f"page_coverage_at_{k}"] = round(page_value, 3)
            complete_page_coverage_by_k[f"complete_page_coverage_at_{k}"] = int(complete_value)
            section_coverage_by_k[f"section_coverage_at_{k}"] = round(section_value, 3)
        rows.append({
            "id": case.id, "type": case.type, "question": case.question,
            "platform": case.platform if scope else None,
            "rank": rank,
            "mrr": round(1 / rank, 3) if rank else 0.0,
            **hit_at_k,
            "top_score": chunks[0].score if chunks else None,
            "hit_score": chunks[rank - 1].score if rank else None,
            "expected_pages": case.expected_pages,
            "retrieved_expected_pages": retrieved_pages,
            "missing_expected_pages": missing_pages,
            "expected_sections": case.expected_sections,
            "retrieved_expected_sections": retrieved_sections,
            "missing_expected_sections": missing_sections,
            "represented_sections": represented_sections,
            "page_coverage_at_5": round(page_at_5, 3),
            "complete_page_coverage_at_5": int(complete_at_5),
            "section_coverage_at_5": round(section_at_5, 3),
            **page_coverage_by_k,
            **complete_page_coverage_by_k,
            **section_coverage_by_k,
            "top_pages": [chunk.page_number for chunk in chunks[:5]],
            "top_chunks": [
                {
                    "rank": index,
                    "page_number": chunk.page_number,
                    "section": chunk.section_heading,
                    "score": chunk.score,
                    "source_reference": chunk.source_reference,
                }
                for index, chunk in enumerate(chunks[:5], start=1)
            ],
        })
    return rows


def summarize_ranks(rows: list[dict]) -> dict:
    """hit@k = share of answerable questions whose right page is within the first k chunks; mrr = mean 1/rank."""
    answerable = [r for r in rows if r["type"] == "answerable" and "error" not in r]
    n = len(answerable)
    summary = {"answerable_checked": n}
    for k in CUTOFFS:
        summary[f"hit@{k}"] = f"{sum(1 for r in answerable if r['rank'] and r['rank'] <= k)}/{n}"
    summary["mrr"] = round(sum(1 / r["rank"] for r in answerable if r["rank"]) / n, 3) if n else None
    for k in CUTOFFS:
        page_key = f"page_coverage_at_{k}"
        complete_key = f"complete_page_coverage_at_{k}"
        section_key = f"section_coverage_at_{k}"
        if n and all(page_key in r for r in answerable):
            summary[f"page_coverage@{k}"] = round(
                sum(r[page_key] for r in answerable) / n, 3
            )
            summary[f"complete_page_coverage@{k}"] = round(
                sum(r[complete_key] for r in answerable) / n, 3
            )
            summary[f"section_coverage@{k}"] = round(
                sum(r[section_key] for r in answerable) / n, 3
            )
    if n:
        summary["page_coverage@5"] = round(
            sum(r["page_coverage_at_5"] for r in answerable) / n, 3
        )
        summary["complete_page_coverage@5"] = round(
            sum(r["complete_page_coverage_at_5"] for r in answerable) / n, 3
        )
        summary["section_coverage@5"] = round(
            sum(r["section_coverage_at_5"] for r in answerable) / n, 3
        )
    hits = [r["hit_score"] for r in answerable if r["rank"] and r["rank"] <= 5]
    others = [r["top_score"] for r in rows if r["type"] != "answerable" and r.get("top_score") is not None]
    summary["lowest_top5_hit_score"] = min(hits) if hits else None
    summary["highest_unrelated_top_score"] = max(others) if others else None
    summary["errors"] = sum("error" in r for r in rows)
    return summary


def format_rows(rows: list[dict], depth: int) -> str:
    lines = [f"{'ID':<5}{'TYPE':<17}{'RANK':<7}{'TOP':<8}{'AT HIT':<8}TOP-5 PAGES / QUESTION  [platform scope]"]
    for r in rows:
        if "error" in r:
            lines.append(f"{r['id']:<5}{r['type']:<17}ERROR {r['error']}")
            continue
        if r["type"] == "answerable":
            rank = str(r["rank"]) if r["rank"] else f">{depth}"
        else:
            rank = "-"
        top = "-" if r["top_score"] is None else f"{r['top_score']:.3f}"
        at_hit = "-" if r["hit_score"] is None else f"{r['hit_score']:.3f}"
        lines.append(f"{r['id']:<5}{r['type']:<17}{rank:<7}{top:<8}{at_hit:<8}{r['top_pages']}  {r['question'][:45]}"
                     + (f"  [{r['platform']}]" if r.get("platform") else ""))
    lines.append("")
    lines += [f"{key}: {value}" for key, value in summarize_ranks(rows).items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Free retrieval-only check (no LLM)")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--depth", type=int, default=MAX_TOP_K, help=f"how many chunks to search (1-{MAX_TOP_K})")
    parser.add_argument("--only", help="comma-separated question ids to run")
    parser.add_argument("--skip", help="comma-separated question ids to leave out")
    parser.add_argument("--ignore-platform", action="store_true", help="search all platforms even if a question names one")
    parser.add_argument("--out", type=Path, help="also write the rows and summary as JSON to this file")
    args = parser.parse_args(argv)
    if not 1 <= args.depth <= MAX_TOP_K:
        print(f"--depth must be between 1 and {MAX_TOP_K}")
        return 2

    from app.rag.embeddings import get_embedder
    from app.rag.retriever import Retriever
    from app.rag.vector_store import get_store

    try:
        cases = select_cases(load_cases(args.dataset), split_ids(args.only), split_ids(args.skip))
        embedder = get_embedder()
    except Exception as exc:  # bad question file or unsupported embedder
        print(f"Cannot start: {getattr(exc, 'detail', exc)}")
        return 2
    retriever = Retriever(get_store(), embedder, top_k=args.depth, min_score=0.0)
    print(f"embedding={embedder.profile} depth={args.depth} questions={len(cases)}\n")
    rows = retrieval_rows(cases, retriever, args.depth, use_platform=not args.ignore_platform)
    print(format_rows(rows, args.depth))
    if args.out:
        args.out.write_text(json.dumps({"summary": summarize_ranks(rows), "rows": rows}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())