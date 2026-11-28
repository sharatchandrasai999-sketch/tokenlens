"""API: complete -> persist -> review queue -> decide, end to end."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tokenlens.api.main import create_app
from tokenlens.cache import SemanticCache
from tokenlens.pipeline import Pipeline, mock_call
from tokenlens.pricing import load_prices

PRICES = load_prices()


@pytest.fixture()
def client(tmp_path):
    pipe = Pipeline(PRICES, call_model=mock_call, cache=SemanticCache())
    app = create_app(db_path=tmp_path / "api.db", pipeline=pipe)
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "version": "0.2.0"}


def test_dashboard_serves_html(client):
    r = client.get("/dashboard")
    assert r.status_code == 200
    assert "TokenLens" in r.text
    assert "Review queue" in r.text


def test_complete_and_list(client):
    r = client.post(
        "/v1/requests/complete",
        json={"prompt": "What is the capital of France?", "task": "chat"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["response"]
    rows = client.get("/v1/requests").json()
    assert len(rows) == 1
    assert rows[0]["request_id"] == body["request_id"]
    detail = client.get(f"/v1/requests/{body['request_id']}").json()
    assert detail["prompt"] == "What is the capital of France?"
    assert client.get("/v1/requests/nope").status_code == 404


def test_ambiguous_flow_approve_serves_cached(client):
    first = client.post(
        "/v1/requests/complete",
        json={"prompt": "What is the capital of France?", "task": "chat"},
    ).json()
    r = client.post(
        "/v1/requests/complete",
        json={"prompt": "What is the capital city of France?", "task": "chat"},
    )
    assert r.json()["status"] == "needs_human_review"
    assert r.json()["pending_action"] == "serve_cached"
    queue = client.get("/v1/review-queue").json()
    assert len(queue) == 1
    rid = queue[0]["request_id"]
    updated = client.post(
        f"/v1/requests/{rid}/review",
        json={"decision": "approve", "reviewer": "sharat", "note": "same question"},
    )
    assert updated.status_code == 200
    assert updated.json()["status"] == "cached"
    assert updated.json()["response"] == first["response"]
    assert client.get("/v1/review-queue").json() == []
    # A decided review cannot be decided again.
    again = client.post(
        f"/v1/requests/{rid}/review",
        json={"decision": "deny", "reviewer": "sharat"},
    )
    assert again.status_code == 409
    assert (
        client.post(
            "/v1/requests/nope/review",
            json={"decision": "approve", "reviewer": "sharat"},
        ).status_code
        == 404
    )


def test_metrics_and_prometheus(client):
    client.post(
        "/v1/requests/complete",
        json={"prompt": "What is the capital of France?", "task": "chat"},
    )
    m = client.get("/v1/metrics").json()
    assert m["total_requests"] == 1
    assert m["by_status"]["ok"] == 1
    assert "pipeline" in m
    text = client.get("/metrics").text
    assert 'tokenlens_requests_total{status="ok"} 1' in text
