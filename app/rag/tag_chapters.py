"""Tag the chunks already stored for a PDF with chapter / platform / breadcrumb, taken from its bookmarks.

No embeddings are made and no chunk is deleted: only three payload fields are added to existing points.
Running it again just writes the same values.

    python -m app.rag.tag_chapters <document_id>                    (dry run: shows the plan, writes nothing)
    python -m app.rag.tag_chapters <document_id> --pages 32 100     (also show the tag of those pages)
    python -m app.rag.tag_chapters <document_id> --apply            (write the tags)
"""
import argparse
import sys
import uuid
from collections import Counter
from typing import Callable

import pymupdf

from app.database.models import Document
from app.database.session import SessionLocal
from app.rag.chapters import SHARED_PLATFORM, WORKLOAD_CHAPTER, Segment, build_segments, segment_for_page
from app.rag.vector_store import VectorStore, VectorStoreError, get_store


def pdf_segments(path: str, workload_chapter: str = WORKLOAD_CHAPTER) -> list[Segment]:
    with pymupdf.open(path) as pdf:
        return build_segments(pdf.get_toc(simple=True), pdf.page_count, workload_chapter)


def pages_per_platform(segments: list[Segment]) -> list[tuple[str, int]]:
    """Platform names in the order they first appear, with how many pages each covers."""
    pages: Counter[str] = Counter()
    for s in segments:
        pages[s.platform] += s.end - s.start + 1
    return sorted(pages.items(), key=lambda item: min(s.start for s in segments if s.platform == item[0]))


def apply_tags(store: VectorStore, document_id: str, segments: list[Segment],
               progress: Callable[[int, int], None] | None = None) -> None:
    store.ensure_tag_indexes()
    for done, segment in enumerate(segments, start=1):
        store.tag_pages(document_id, segment.start, segment.end, segment.payload())
        if progress:
            progress(done, len(segments))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tag stored chunks with chapter and platform from the PDF bookmarks")
    parser.add_argument("document_id", type=uuid.UUID)
    parser.add_argument("--apply", action="store_true", help="write the tags (default: dry run)")
    parser.add_argument("--pages", type=int, nargs="*", default=[], help="show the tag of these pages")
    parser.add_argument("--workload-chapter", default=WORKLOAD_CHAPTER,
                        help="level-1 chapter whose level-2 entries are platforms")
    args = parser.parse_args(argv)

    with SessionLocal() as db:
        doc = db.get(Document, args.document_id)
        if doc is None:
            print("Document not found")
            return 2
        kind, path = doc.kind, doc.stored_path
    if kind != "pdf":
        print("Only PDF documents have bookmarks to read")
        return 2
    segments = pdf_segments(path, args.workload_chapter)
    if not segments:
        print("This PDF has no usable bookmarks, so nothing can be tagged.")
        return 2

    print(f"{len(segments)} page ranges from the bookmarks. Platforms and the pages they cover:")
    for name, count in pages_per_platform(segments):
        print(f"  {name:<45} {count} pages" + ("   (not specific to one platform)" if name == SHARED_PLATFORM else ""))
    for page in args.pages:
        found = segment_for_page(segments, page)
        print(f"page {page}: " + (f"{found.platform} | {found.breadcrumb}" if found else "no tag (before the first bookmark)"))
    if not args.apply:
        print("\nDry run: nothing was written. Add --apply to write these tags.")
        return 0

    try:
        store = get_store()
        total = store.count_document_points(str(args.document_id))
        if total == 0:
            print("The vector database has no chunks for this document. Index it first.")
            return 1
        apply_tags(store, str(args.document_id), segments,
                   progress=lambda d, n: print(f"\r{d}/{n} ranges", end="", flush=True))
        tagged = store.count_document_points(str(args.document_id), tagged_only=True)
    except VectorStoreError as exc:
        print(f"\nStopped: {exc}\nRun the same command again; writing the same tags twice is harmless.")
        return 1
    print(f"\nDone: {tagged} of {total} chunks now carry a chapter and platform tag.")
    return 0 if tagged else 1


if __name__ == "__main__":
    sys.exit(main())