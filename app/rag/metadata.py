"""Metadata that travels with every chunk into the vector database.

Unknown values stay None; nothing is guessed.
"""
import uuid

from app.database.models import Document
from app.ingestion.chunking import Chunk


def chunk_point_id(document_id: uuid.UUID, chunk_index: int) -> str:
    """Stable id for one chunk. Qdrant needs a UUID or an integer as point id.

    The same document and chunk number always give the same id, so indexing a document
    again overwrites its points instead of creating duplicates.
    """
    return str(uuid.uuid5(document_id, str(chunk_index)))


def source_reference(doc: Document, chunk: Chunk) -> str:
    """Human-readable citation, for example: guide.pdf (version 13.1.1.18), p. 22, section "About"."""
    ref = doc.original_filename
    version = doc.document_version or doc.product_version
    if version:
        ref += f" (version {version})"
    if chunk.page is not None:
        ref += f", p. {chunk.page}"
    if chunk.section:
        ref += f', section "{chunk.section}"'
    return ref


def build_chunk_metadata(doc: Document, chunk: Chunk) -> dict:
    return {
        "document_id": str(doc.id),
        "document_name": doc.original_filename,
        "document_type": doc.document_type,
        "oem": doc.oem,
        "product_name": doc.product_name,
        "product_version": doc.product_version,
        "operating_system": doc.operating_system,
        "document_version": doc.document_version,
        "page_number": chunk.page,
        "section_heading": chunk.section,
        "chunk_index": chunk.index,
        "chunk_id": f"{doc.id}:{chunk.index}",
        "source_reference": source_reference(doc, chunk),
    }