import hashlib
import logging
import re
import uuid
from enum import Enum
from pathlib import Path

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.models import Document
from app.database.session import get_db
from app.ingestion.extract import SUPPORTED, extract_text

router = APIRouter(prefix="/documents", tags=["documents"])
logger = logging.getLogger(__name__)

# First bytes a real file of each type must start with.
MAGIC = {".pdf": b"%PDF", ".docx": b"PK", ".xlsx": b"PK"}


class DocumentType(str, Enum):
    sow = "sow"
    manual = "manual"
    sop = "sop"
    other = "other"


def _clean(value: str | None, limit: int = 100) -> str | None:
    """Blank form fields become NULL (unknown), never an invented value."""
    value = (value or "").strip()
    return value[:limit] or None


@router.post("", status_code=201)
async def upload_document(
    file: UploadFile,
    db: Session = Depends(get_db),
    document_type: DocumentType | None = Form(None),
    oem: str | None = Form(None),
    product_name: str | None = Form(None),
    product_version: str | None = Form(None),
    operating_system: str | None = Form(None),
    document_version: str | None = Form(None),
):
    settings = get_settings()
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(400, "Only PDF, DOCX and XLSX files are accepted")

    limit = settings.max_upload_mb * 1024 * 1024
    doc_id = str(uuid.uuid4())
    base = Path(settings.storage_dir)
    (base / "uploads").mkdir(parents=True, exist_ok=True)
    (base / "text").mkdir(parents=True, exist_ok=True)
    stored = base / "uploads" / f"{doc_id}{suffix}"  # generated name, never the client's

    # Stream to disk in 1 MB pieces: memory use stays small however big the file is.
    size, digest, first = 0, hashlib.sha256(), b""
    too_big = False
    with stored.open("wb") as out:
        while True:
            piece = await file.read(1024 * 1024)
            if not piece:
                break
            if size == 0:
                first = piece[:8]
            size += len(piece)
            if size > limit:
                too_big = True
                break
            digest.update(piece)
            out.write(piece)
    if too_big:
        stored.unlink(missing_ok=True)
        raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB")
    if not first.startswith(MAGIC[suffix]):
        stored.unlink(missing_ok=True)
        raise HTTPException(400, "File content does not match its extension")

    try:
        text = extract_text(stored)
    except Exception:
        stored.unlink(missing_ok=True)
        logger.exception("Extraction failed for %s", doc_id)
        raise HTTPException(422, "Could not read this file; it may be damaged or protected")

    text_file = base / "text" / f"{doc_id}.txt"
    text_file.write_text(text, encoding="utf-8")
    doc = Document(
        id=uuid.UUID(doc_id),
        original_filename=(file.filename or "")[:255],
        kind=suffix.lstrip("."),
        size_bytes=size,
        sha256=digest.hexdigest(),
        characters_extracted=len(text),
        # a PDF with almost no text is usually a scan and needs OCR
        needs_ocr=suffix == ".pdf" and len(re.sub(r"\[page \d+\]", "", text).strip()) < 20,
        stored_path=str(stored),
        text_path=str(text_file),
        document_type=document_type.value if document_type else None,
        oem=_clean(oem),
        product_name=_clean(product_name),
        product_version=_clean(product_version, 50),
        operating_system=_clean(operating_system),
        document_version=_clean(document_version, 50),
    )
    db.add(doc)
    try:
        db.commit()
    except Exception:
        db.rollback()
        stored.unlink(missing_ok=True)
        text_file.unlink(missing_ok=True)
        logger.exception("Saving document %s failed", doc_id)
        raise HTTPException(503, "Could not save the document record")
    db.refresh(doc)
    return _view(doc)


def _view(doc: Document) -> dict:
    return {
        "id": str(doc.id),
        "original_filename": doc.original_filename,
        "kind": doc.kind,
        "size_bytes": doc.size_bytes,
        "sha256": doc.sha256,
        "characters_extracted": doc.characters_extracted,
        "needs_ocr": doc.needs_ocr,
        "document_type": doc.document_type,
        "oem": doc.oem,
        "product_name": doc.product_name,
        "product_version": doc.product_version,
        "operating_system": doc.operating_system,
        "document_version": doc.document_version,
        "uploaded_at": doc.uploaded_at.isoformat(),
    }


@router.get("/{doc_id}")
def get_document(doc_id: uuid.UUID, db: Session = Depends(get_db)):
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(404, "Document not found")
    return _view(doc)