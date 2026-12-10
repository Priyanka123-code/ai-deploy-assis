from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.pages import PageText


@dataclass
class Chunk:
    index: int
    text: str
    page: int | None
    section: str | None


def chunk_pages(pages: list[PageText], chunk_size: int = 1000, chunk_overlap: int = 150) -> list[Chunk]:
    """Split text into pieces of at most chunk_size characters.

    A chunk never crosses a page (or DOCX heading), so every chunk has one exact
    page and section to cite.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks: list[Chunk] = []
    for page in pages:
        for piece in splitter.split_text(page.text):
            if piece.strip():
                chunks.append(Chunk(index=len(chunks), text=piece, page=page.page, section=page.section))
    return chunks