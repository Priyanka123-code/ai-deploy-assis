"""Extract manuals as sections of text that remember their page and heading.

PDF: one item per page; the section name comes from the PDF's table of contents
(bookmarks) when it has one, otherwise it is left empty.
DOCX: one item per heading; page numbers do not exist in a DOCX, so page is None.
"""
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from docx import Document
from docx.table import Table


@dataclass
class PageText:
    text: str
    page: int | None
    section: str | None


_LONE_BULLET = re.compile(r"(?m)^([•●▪◦])[ \t]*\n(?=[^\n])")


def _join_bullets(text: str) -> str:
    """PDFs often put the bullet and its text on separate lines; put them back together."""
    return _LONE_BULLET.sub(r"\1 ", text)


def _shape(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip())


EDGE_LINES = 3  # headers and footers sit within this many lines of the page edge


def _edge_indexes(count: int) -> set[int]:
    return set(range(min(EDGE_LINES, count))) | set(range(max(0, count - EDGE_LINES), count))


def _strip_running_lines(pages: list["PageText"], min_pages: int = 20, share: float = 0.3) -> list["PageText"]:
    """Remove page headers and footers.

    A header or footer is a short line near the top or bottom of a page that repeats on many
    pages, apart from its numbers (page numbers change on every page, so digits are ignored).
    Lines in the middle of a page are never removed.
    """
    if len(pages) < min_pages:
        return pages
    counts: Counter[str] = Counter()
    for page in pages:
        lines = page.text.splitlines()
        edge = _edge_indexes(len(lines))
        counts.update({_shape(lines[i]) for i in edge if lines[i].strip() and len(lines[i]) <= 150})
    noise = {shape for shape, n in counts.items() if n >= share * len(pages)}
    cleaned = []
    for page in pages:
        lines = page.text.splitlines()
        edge = _edge_indexes(len(lines))
        kept = [line for i, line in enumerate(lines) if not (i in edge and _shape(line) in noise)]
        text = "\n".join(kept).strip()
        if text:
            cleaned.append(PageText(text=text, page=page.page, section=page.section))
    return cleaned


def _pdf_pages(path: Path) -> list[PageText]:
    out = []
    with pymupdf.open(path) as pdf:
        toc = pdf.get_toc(simple=True)  # [[level, title, page], ...]
        for number, page in enumerate(pdf, start=1):
            section = None
            for _level, title, toc_page in toc:
                if toc_page <= number:
                    section = title
                else:
                    break
            text = _join_bullets(page.get_text()).strip()
            if text:
                out.append(PageText(text=text, page=number, section=section))
    return _strip_running_lines(out)


def _docx_sections(path: Path) -> list[PageText]:
    doc = Document(path)
    out: list[PageText] = []
    heading: str | None = None
    lines: list[str] = []

    def flush():
        text = "\n".join(lines).strip()
        if text:
            out.append(PageText(text=text, page=None, section=heading))
        lines.clear()

    for item in doc.iter_inner_content():
        if isinstance(item, Table):
            for row in item.rows:
                lines.append(" | ".join(c.text.strip() for c in row.cells))
        elif item.style is not None and item.style.name.startswith("Heading"):
            flush()
            heading = item.text.strip() or heading
        elif item.text.strip():
            lines.append(item.text)
    flush()
    return out


def extract_pages(path: Path) -> list[PageText]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf_pages(path)
    if suffix == ".docx":
        return _docx_sections(path)
    raise ValueError(f"Manuals must be PDF or DOCX, got {suffix}")