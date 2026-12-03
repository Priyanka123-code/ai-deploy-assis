import hashlib
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile

from app.core.config import get_settings
from app.ingestion.extract import SUPPORTED, extract_text

router = APIRouter(prefix="/documents", tags=["documents"])
logger = logging.getLogger(__name__)

# First bytes a real file of each type must start with.
MAGIC = {".pdf": b"%PDF", ".docx": b"PK", ".xlsx": b"PK"}


@router.post("", status_code=201)
async def upload_document(file: UploadFile):
    settings = get_settings()
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(400, "Only PDF, DOCX and XLSX files are accepted")

    limit = settings.max_upload_mb * 1024 * 1024
    content = await file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB")
    if not content.startswith(MAGIC[suffix]):
        raise HTTPException(400, "File content does not match its extension")

    doc_id = str(uuid.uuid4())
    base = Path(settings.storage_dir)
    (base / "uploads").mkdir(parents=True, exist_ok=True)
    (base / "text").mkdir(parents=True, exist_ok=True)
    stored = base / "uploads" / f"{doc_id}{suffix}"  # generated name, never the client's
    stored.write_bytes(content)

    try:
        text = extract_text(stored)
    except Exception:
        stored.unlink(missing_ok=True)
        logger.exception("Extraction failed for %s", doc_id)
        raise HTTPException(422, "Could not read this file; it may be damaged or protected")

    (base / "text" / f"{doc_id}.txt").write_text(text, encoding="utf-8")
    meta = {
        "id": doc_id,
        "original_filename": file.filename,
        "kind": suffix.lstrip("."),
        "size_bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "characters_extracted": len(text),
        # a PDF with almost no text is usually a scan and needs OCR
        "needs_ocr": suffix == ".pdf" and len(re.sub(r"\[page \d+\]", "", text).strip()) < 20,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    }
    (base / "uploads" / f"{doc_id}.json").write_text(json.dumps(meta, indent=2))
    return meta