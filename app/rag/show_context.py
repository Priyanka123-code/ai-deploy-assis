"""Show exactly what the model would be sent for a question. Uses no Gemini quota (Qdrant and Ollama only).

    python -m app.rag.show_context "Can you tell me how to install the Veeam plug-in for SAP on Oracle?" --platform "Databases and Enterprise Applications"
    add --full to print the whole prompt text, so you can search it for a command or a step.
"""
import argparse
import sys

from app.rag.answer import assemble_chunks, build_prompt


def describe(question: str, chunks: list, full: bool = False) -> str:
    assembled, excluded = assemble_chunks(chunks)
    prompt = build_prompt(question, assembled)
    lines = [f"retrieved={len(chunks)}  sent_to_model={len(assembled)}  left_out={len(excluded)}  prompt_chars={len(prompt)}",
             "", " #  page  kind      score  chunk  start of text"]
    for number, c in enumerate(assembled, start=1):
        index = (c.chunk_id or "").rsplit(":", 1)[-1]
        kind = "neighbor" if c.is_neighbor else "hit"
        lines.append(f"{number:>2}  {c.page_number!s:<5} {kind:<9} {c.score:.3f}  {index:>5}  {' '.join(c.text.split())[:70]}")
    if full:
        lines += ["", prompt]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show the context the model would receive for a question")
    parser.add_argument("question")
    parser.add_argument("--platform", help="search only this platform (plus shared pages)")
    parser.add_argument("--full", action="store_true", help="also print the full prompt text")
    args = parser.parse_args(argv)

    from app.core.config import get_settings
    from app.rag.embeddings import get_embedder
    from app.rag.retriever import Retriever
    from app.rag.vector_store import get_store

    settings = get_settings()
    retriever = Retriever(get_store(), get_embedder(), top_k=settings.retrieval_top_k,
                          min_score=settings.retrieval_min_score, neighbors=settings.retrieval_neighbors)
    scope = {"filters": {"platform": args.platform}} if args.platform else {}
    chunks = retriever.retrieve(args.question, **scope)
    print(f"neighbors={settings.retrieval_neighbors} top_k={settings.retrieval_top_k}\n")
    print(describe(args.question, chunks, args.full))
    return 0


if __name__ == "__main__":
    sys.exit(main())