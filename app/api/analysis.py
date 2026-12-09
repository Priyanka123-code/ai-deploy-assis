import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.sow_analyzer import AnalysisError, analyze_sow
from app.agents.summary import build_summary
from app.database.models import Document, SowAnalysisRecord
from app.database.session import get_db
from app.llm.base import LLMClient, LLMError
from app.llm.factory import get_llm
from app.schemas.sow import SowAnalysis

router = APIRouter(prefix="/documents", tags=["analysis"])
logger = logging.getLogger(__name__)


def _view(rec: SowAnalysisRecord) -> dict:
    return {
        "id": str(rec.id),
        "document_id": str(rec.document_id),
        "model": rec.model,
        "created_at": rec.created_at.isoformat(),
        "analysis": rec.analysis,
    }


@router.post("/{doc_id}/analyze", status_code=201)
def analyze_document(doc_id: uuid.UUID, db: Session = Depends(get_db), llm: LLMClient = Depends(get_llm)):
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(404, "Document not found")
    if doc.needs_ocr:
        raise HTTPException(422, "This PDF looks scanned; text extraction needs OCR first")
    text_path = Path(doc.text_path)
    if not text_path.exists():
        raise HTTPException(410, "Extracted text file is missing")

    try:
        analysis = analyze_sow(text_path.read_text(encoding="utf-8"), llm)
    except AnalysisError as exc:
        logger.warning("Analysis rejected for %s: %s", doc_id, exc)
        raise HTTPException(502, str(exc))
    except LLMError as exc:
        logger.warning("LLM call failed for %s: %s", doc_id, exc)
        raise HTTPException(502, "The LLM request failed; try again")

    rec = SowAnalysisRecord(document_id=doc.id, model=llm.model_name, analysis=analysis.model_dump())
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return _view(rec)


def _latest(db: Session, doc_id: uuid.UUID) -> SowAnalysisRecord:
    rec = db.scalars(
        select(SowAnalysisRecord)
        .where(SowAnalysisRecord.document_id == doc_id)
        .order_by(SowAnalysisRecord.created_at.desc())
        .limit(1)
    ).first()
    if rec is None:
        raise HTTPException(404, "No analysis for this document yet")
    return rec


@router.get("/{doc_id}/analysis")
def latest_analysis(doc_id: uuid.UUID, db: Session = Depends(get_db)):
    return _view(_latest(db, doc_id))


@router.get("/{doc_id}/analysis/summary")
def analysis_summary(doc_id: uuid.UUID, db: Session = Depends(get_db)):
    rec = _latest(db, doc_id)
    return {"analysis_id": str(rec.id), "model": rec.model, **build_summary(SowAnalysis.model_validate(rec.analysis))}