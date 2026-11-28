"""API skeleton: /health answers (full routes land in Phase 5)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tokenlens.api.main import app


def test_health() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "0.2.0"}
