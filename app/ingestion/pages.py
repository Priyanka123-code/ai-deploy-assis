"""Extract manuals as sections of text that remember their page and heading.

PDF: one item per page; the section name comes from the PDF's table of contents
(bookmarks) when it has one. Without bookmarks, numbered headings ("6. Create a backup
job") start new sections.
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
MIN_PAGES_FOR_RUNNING_LINES = 3  # with fewer pages a repeated line proves nothing


def _edge_indexes(count: int) -> set[int]:
    return set(range(min(EDGE_LINES, count))) | set(range(max(0, count - EDGE_LINES), count))


def _strip_running_lines(pages: list["PageText"], min_pages: int = 20, share: float = 0.3) -> list["PageText"]:
    """Remove page headers and footers.

    A header or footer is a short line near the top or bottom of a page that repeats on many
    pages, apart from its numbers (page numbers change on every page, so digits are ignored).
    Documents of 20+ pages use `share` of the pages; documents of 3-19 pages need the line on
    every page. Lines in the middle of a page are never removed.
    """
    if len(pages) < MIN_PAGES_FOR_RUNNING_LINES:
        return pages
    if len(pages) < min_pages:
        share = 1.0  # short document: only lines present on every page count as running text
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


_NUMBERED_HEADING = re.compile(r"^(\d{1,2})\.\s+([A-Z][^\n]{2,80})$")


def _heading_number(line: str) -> int | None:
    """Number of a line like "6. Create a backup job", or None if it does not look like a heading.

    Headings do not end like a sentence. Procedure steps ("3. Enter a job name.") do.
    """
    match = _NUMBERED_HEADING.match(line.strip())
    if not match or match.group(2).rstrip().endswith((".", "!", "?", ":", ";", ",")):
        return None
    return int(match.group(1))


def _split_by_headings(pages: list[PageText]) -> list[PageText]:
    """For PDFs without a table of contents: start a new section at each numbered heading.

    Headings must count up 1, 2, 3... in order, so numbered steps inside a procedure are
    not mistaken for headings. A section carries over to the following pages until the next
    heading. A heuristic: it only runs when the PDF has no bookmarks.
    """
    out: list[PageText] = []
    heading: str | None = None
    expected = 1
    for page in pages:
        lines: list[str] = []

        def flush():
            text = "\n".join(lines).strip()
            if text:
                out.append(PageText(text=text, page=page.page, section=heading))
            lines.clear()

        for line in page.text.splitlines():
            if _heading_number(line) == expected:
                flush()
                heading = line.strip()
                expected += 1
            lines.append(line)
        flush()
    return out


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
    out = _strip_running_lines(out)
    return out if toc else _split_by_headings(out)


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