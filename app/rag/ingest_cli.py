"""Index a big document from the command line, with progress, and resume after any failure.

    python -m app.rag.ingest_cli <document_id>                     (continue or start)
    python -m app.rag.ingest_cli <document_id> --from-page 1 --to-page 300
    python -m app.rag.ingest_cli <document_id> --fresh             (delete its old points first)

Chunks that are already stored are skipped, so running the same command again after an error
(rate limit, network) continues where it stopped.
"""
import argparse
import sys
import time
import uuid

from app.database.models import Document
from app.database.session import SessionLocal
from app.rag.embeddings import EmbeddingError, get_embedder
from app.rag.ingest import IngestError, ingest_document
from app.rag.vector_store import VectorStoreError, get_store


def _fmt(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m" if seconds >= 3600 else f"{seconds // 60}m{seconds % 60:02d}s"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index a stored document into the vector database")
    parser.add_argument("document_id", type=uuid.UUID)
    parser.add_argument("--from-page", type=int)
    parser.add_argument("--to-page", type=int)
    parser.add_argument("--fresh", action="store_true", help="delete the document's existing points first")
    parser.add_argument("--batch", type=int, default=64, help="chunks per round")
    parser.add_argument("--pause", type=float, default=0.0, help="seconds to wait after each round (0 is fine for local Ollama)")
    args = parser.parse_args(argv)

    with SessionLocal() as db:
        doc = db.get(Document, args.document_id)
        if doc is None:
            print("Document not found")
            return 2
        try:
            embedder = get_embedder()
            store = get_store()
            if args.fresh:
                print(f"Deleted {store.delete_document(str(doc.id))} old points")
                print("Preparing chunks (the first run reads the whole PDF, later runs reuse a saved copy)...")
            started = time.time()

            def progress(done: int, total: int, skipped: int) -> None:
                elapsed = time.time() - started
                worked = done - skipped
                eta = elapsed / worked * (total - done) if worked else 0
                print(f"\r{done}/{total} chunks ({done * 100 // total}%), {skipped} already present, "
                      f"elapsed {_fmt(elapsed)}, about {_fmt(eta)} left   ", end="", flush=True)

            result = ingest_document(
                doc, embedder, store, page_from=args.from_page, page_to=args.to_page,
                resume=True, batch_size=args.batch, pause=args.pause, progress=progress,
            )
        except (IngestError, EmbeddingError, VectorStoreError) as exc:
            print(f"\nStopped: {exc}\nRun the same command again to continue where it stopped.")
            return 1
    print(f"\nDone: {result.chunks_indexed} chunks newly indexed, {result.chunks_skipped} were already there "
          f"({result.embedding_model}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())