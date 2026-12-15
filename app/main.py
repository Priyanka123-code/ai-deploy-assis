"""Application entry point."""
import logging

from fastapi import FastAPI

from app.api import health
from app.api import documents
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.api import analysis

from app.api.rag import router as rag_router


settings = get_settings()
setup_logging(settings.log_level)

app = FastAPI(title=settings.app_name, version="0.1.0")
app.include_router(health.router)
app.include_router(documents.router)
app.include_router(analysis.router)
app.include_router(rag_router)

logging.getLogger(__name__).info("%s started", settings.app_name)
