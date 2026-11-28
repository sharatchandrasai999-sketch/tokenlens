"""FastAPI backend (Phase 5): pipeline as a service.

Every request the API runs is persisted to SQLite with its full
payload and review state, so the dashboard and the review queue read
from the same store the pipeline writes.

Endpoints:
  GET  /health                  liveness
  GET  /  and  /dashboard       the single-file dashboard
  POST /v1/requests/complete    run a prompt through the pipeline
  GET  /v1/requests             list recent requests (status filter)
  GET  /v1/requests/{id}        one request, full detail
  GET  /v1/review-queue         requests awaiting human review
  POST /v1/requests/{id}/review approve or deny a pending review
  GET  /v1/metrics             totals, cache, latency, pending reviews
  GET  /metrics                Prometheus exposition
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from ..cache import SemanticCache
from ..config import settings
from ..models import PipelineResult
from ..pipeline import Pipeline, mock_call
from ..pricing import load_prices
from ..store import RequestStore
from ..telemetry import configure_logging, log

configure_logging()

_DASHBOARD = Path(__file__).resolve().parent / "dashboard.html"


class CompleteRequest(BaseModel):
    prompt: str
    task: str = "chat"
    output_tokens: int | None = None
    model: str | None = None


class ReviewRequest(BaseModel):
    decision: Literal["approve", "deny"]
    reviewer: str = Field(min_length=1)
    note: str = ""


def create_app(
    db_path: str | Path | None = None,
    pipeline: Pipeline | None = None,
) -> FastAPI:
    store = RequestStore(db_path or settings.database_path)
    pipe = pipeline or Pipeline(
        load_prices(),
        call_model=mock_call,
        cache=SemanticCache(),
    )
    app = FastAPI(
        title="TokenLens",
        version="0.2.0",
        description="Count tokens and see LLM cost before you spend.",
    )
    app.state.store = store
    app.state.pipeline = pipe

    @app.middleware("http")
    async def log_requests(request: Request, call_next):  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        response = await call_next(request)
        log.info(
            "http request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": "0.2.0"}

    @app.get("/", response_class=HTMLResponse)
    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard() -> str:
        return _DASHBOARD.read_text(encoding="utf-8")

    @app.post("/v1/requests/complete", status_code=200)
    def complete(body: CompleteRequest) -> PipelineResult:
        result = pipe.complete(
            body.prompt,
            task=body.task,
            output_tokens=body.output_tokens,
            model=body.model,
        )
        store.save(result, body.prompt, body.task)
        return result

    @app.get("/v1/requests")
    def list_requests(status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        return store.list_requests(limit=limit, status=status)

    @app.get("/v1/requests/{request_id}")
    def get_request(request_id: str) -> dict[str, Any]:
        row = store.get(request_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"unknown request {request_id}")
        return row

    @app.get("/v1/review-queue")
    def review_queue(limit: int = 50) -> list[dict[str, Any]]:
        return store.review_queue(limit=limit)

    @app.post("/v1/requests/{request_id}/review")
    def review(request_id: str, body: ReviewRequest) -> dict[str, Any]:
        try:
            updated = store.apply_review(
                request_id,
                decision=body.decision,
                reviewer=body.reviewer,
                note=body.note,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"unknown request {request_id}")
        return updated

    @app.get("/v1/metrics")
    def metrics() -> dict[str, Any]:
        combined = store.metrics()
        combined["pipeline"] = pipe.stats()
        return combined

    @app.get("/metrics")
    def prometheus() -> Response:
        return Response(content=app.state.store.prometheus(), media_type="text/plain")

    return app


app = create_app()
