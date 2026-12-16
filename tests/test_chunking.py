import pymupdf
import pytest
from docx import Document

from app.ingestion.chunking import chunk_pages
from app.ingestion.pages import PageText, _join_bullets, extract_pages


def _pdf(path, pages, toc=None):
    d = pymupdf.open()
    for text in pages:
        d.new_page().insert_textbox(pymupdf.Rect(50, 50, 550, 780), text)
    if toc:
        d.set_toc(toc)
    d.save(path)
    d.close()


def test_pdf_pages_and_sections_from_toc(tmp_path):
    p = tmp_path / "m.pdf"
    _pdf(p, ["Install the server.", "Install the proxy.", "Configure jobs."],
         toc=[[1, "Installation", 1], [1, "Configuration", 3]])
    pages = extract_pages(p)
    assert [(x.page, x.section) for x in pages] == [(1, "Installation"), (2, "Installation"), (3, "Configuration")]


def test_pdf_without_toc_has_no_section_and_blank_pages_skipped(tmp_path):
    p = tmp_path / "m.pdf"
    _pdf(p, ["Some text here.", "   "])
    pages = extract_pages(p)
    assert len(pages) == 1 and pages[0].section is None and pages[0].page == 1


def test_docx_sections_follow_headings_and_tables(tmp_path):
    p = tmp_path / "sop.docx"
    d = Document()
    d.add_heading("Prerequisites", level=1)
    d.add_paragraph("Windows Server is required.")
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text = "RAM"
    t.rows[0].cells[1].text = "16 GB"
    d.add_heading("Installation", level=1)
    d.add_paragraph("Run the installer.")
    d.save(p)
    pages = extract_pages(p)
    assert [x.section for x in pages] == ["Prerequisites", "Installation"]
    assert "RAM | 16 GB" in pages[0].text and pages[0].page is None


def test_chunks_respect_size_keep_page_and_never_cross_pages():
    long_text = " ".join(f"Sentence number {i} about the backup proxy." for i in range(80))
    pages = [PageText(long_text, 4, "Proxy"), PageText("Short page.", 5, "Proxy")]
    chunks = chunk_pages(pages, chunk_size=300, chunk_overlap=50)
    assert all(len(c.text) <= 300 for c in chunks)
    assert {c.page for c in chunks} == {4, 5}
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert chunks[-1].text == "Short page." and chunks[-1].page == 5
    assert len([c for c in chunks if c.page == 4]) > 1


def test_overlap_repeats_text_between_neighbours():
    text = " ".join(f"word{i}" for i in range(200))
    chunks = chunk_pages([PageText(text, 1, None)], chunk_size=200, chunk_overlap=60)
    assert any(chunks[i].text.split()[-1] in chunks[i + 1].text for i in range(len(chunks) - 1))


def test_bad_overlap_is_rejected():
    with pytest.raises(ValueError):
        chunk_pages([PageText("text", 1, None)], chunk_size=100, chunk_overlap=100)


def test_footers_removed_and_bullets_joined(tmp_path):
    p = tmp_path / "long.pdf"
    d = pymupdf.open()
    for n in range(1, 31):
        page = d.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 700),
                            f"Unique content {chr(96 + (n % 26 or 26)) * 4} for page {n}.\nMiddle line\nMiddle two\nMiddle three")
        footer = f"{n} | Product | User Guide | 1.2.3" if n % 2 == 0 else f"1.2.3 | User Guide | Product | {n}"
        page.insert_text((50, 800), footer)
    d.save(p)
    d.close()
    pages = extract_pages(p)
    assert len(pages) == 30
    assert all("User Guide" not in x.text for x in pages)
    assert all("Unique content" in x.text for x in pages)


def test_short_documents_keep_all_lines(tmp_path):
    p = tmp_path / "short.pdf"
    _pdf(p, ["Same line\nA", "Same line\nB"])
    assert all("Same line" in x.text for x in extract_pages(p))


def test_repeated_line_in_the_middle_of_pages_is_kept(tmp_path):
    p = tmp_path / "notes.pdf"
    d = pymupdf.open()
    for n in range(1, 31):
        d.new_page().insert_textbox(
            pymupdf.Rect(50, 50, 550, 700),
            f"Heading {chr(96 + (n % 26 or 26)) * 4}\nl2 {n}x\nl3 {n}y\nl4 {n}z\nl5 {n}w\nNote: back up first\nl7 {n}a\nl8 {n}b\nl9 {n}c\nl10 {n}d",
        )
    d.save(p)
    d.close()
    assert all("Note: back up first" in x.text for x in extract_pages(p))


def test_lone_bullets_are_joined_to_their_text():
    raw = "Intro\n• \nMicrosoft SQL Server \n• \nPostgreSQL \nEnd"
    assert _join_bullets(raw) == "Intro\n• Microsoft SQL Server \n• PostgreSQL \nEnd"


# ---------- PDFs without a table of contents ----------
def test_numbered_headings_become_sections_and_carry_over_pages(tmp_path):
    p = tmp_path / "plain.pdf"
    _pdf(p, [
        "Quick Start\nIntro text before any heading.",
        "1. Overview\nWhat this is.\n2. Setup\nProcedure\n1. Open the console.\n2. Enter a name\n3. Save it.",
        "More setup text on the next page.\n3. Run the job\nRun it.",
    ])
    pages = extract_pages(p)
    assert [(x.page, x.section) for x in pages] == [
        (1, None), (2, "1. Overview"), (2, "2. Setup"), (3, "2. Setup"), (3, "3. Run the job"),
    ]
    chunks = chunk_pages(pages)
    assert chunks[1].text.startswith("1. Overview") and chunks[2].text.startswith("2. Setup")
    assert "More setup text" in chunks[3].text and chunks[3].section == "2. Setup"


def test_steps_and_out_of_order_numbers_are_not_headings(tmp_path):
    p = tmp_path / "steps.pdf"
    _pdf(p, ["3. Starts at three\nbody", "1. Install the server.\n2. Configure it\nbody"])
    # "3." cannot be the first heading; "1. Install the server." ends like a sentence;
    # "2. Configure it" is only a heading if 1 was a heading, which it was not.
    assert all(x.section is None for x in extract_pages(p))


def test_pdf_with_toc_is_not_split_by_numbered_lines(tmp_path):
    p = tmp_path / "toc.pdf"
    _pdf(p, ["1. Overview\ntext\n2. Setup\ntext"], toc=[[1, "Installation", 1]])
    pages = extract_pages(p)
    assert len(pages) == 1 and pages[0].section == "Installation"


# ---------- headers and footers in short documents ----------
def test_short_document_lines_on_every_page_are_removed(tmp_path):
    p = tmp_path / "short.pdf"
    d = pymupdf.open()
    for n in range(1, 5):
        page = d.new_page()
        page.insert_textbox(pymupdf.Rect(50, 60, 550, 700),
                            f"Sample lab document header\nPage {n}\nBody line {chr(96 + n) * 4}\nNote: back up first\nmore {n}\nend {n}\nlast {n}")
    d.save(p)
    d.close()
    pages = extract_pages(p)
    assert all("Sample lab document header" not in x.text and f"Page {x.page}" not in x.text for x in pages)
    assert all("Body line" in x.text for x in pages)


def test_short_document_line_on_some_pages_is_kept(tmp_path):
    p = tmp_path / "some.pdf"
    _pdf(p, ["Shared top line\nA body", "Shared top line\nB body", "Different top\nC body", "Other top\nD body"])
    assert sum("Shared top line" in x.text for x in extract_pages(p)) == 2