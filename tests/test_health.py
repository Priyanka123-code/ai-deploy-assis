from fastapi.testclient import TestClient

from app.api import health
from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_when_database_is_up(monkeypatch):
    monkeypatch.setattr(health, "database_is_reachable", lambda: True)
    assert client.get("/ready").status_code == 200


def test_not_ready_when_database_is_down(monkeypatch):
    monkeypatch.setattr(health, "database_is_reachable", lambda: False)
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["database"] == "unreachable"
