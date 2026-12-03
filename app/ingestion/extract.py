"""Extract plain text from PDF, DOCX and XLSX files."""
from pathlib import Path

import fitz  # PyMuPDF
from docx import Document
from openpyxl import load_workbook

SUPPORTED = {".pdf", ".docx", ".xlsx"}


def _pdf(path: Path) -> str:
    parts = []
    with fitz.open(path) as pdf:
        for number, page in enumerate(pdf, start=1):
            parts.append(f"[page {number}]\n{page.get_text().strip()}")
    return "\n\n".join(parts)


def _docx(path: Path) -> str:
    doc = Document(path)
    lines = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(lines)


def _xlsx(path: Path) -> str:
    wb = load_workbook(path, read_only=True, data_only=True)
    lines = []
    for sheet in wb.worksheets:
        lines.append(f"[sheet {sheet.title}]")
        for row in sheet.iter_rows(values_only=True):
            cells = ["" if c is None else str(c) for c in row]
            if any(cells):
                lines.append(" | ".join(cells))
    wb.close()
    return "\n".join(lines)


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf(path)
    if suffix == ".docx":
        return _docx(path)
    if suffix == ".xlsx":
        return _xlsx(path)
    raise ValueError(f"Unsupported file type: {suffix}")