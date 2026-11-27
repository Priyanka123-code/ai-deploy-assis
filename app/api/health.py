"""Health and readiness endpoints."""
from fastapi import APIRouter, Response, status

from app.database.session import database_is_reachable

router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    """Is the application process running?"""
    return {"status": "ok"}


@router.get("/ready")
def ready(response: Response):
    """Can the application do its work, i.e. reach the database?"""
    if database_is_reachable():
        return {"status": "ready", "database": "connected"}
    response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "not ready", "database": "unreachable"}
