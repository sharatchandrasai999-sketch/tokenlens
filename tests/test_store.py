"""SQLite store: persistence, review semantics, metrics."""

from __future__ import annotations

from decimal import Decimal

import pytest

from tokenlens.cache import SemanticCache
from tokenlens.pipeline import Pipeline, mock_call
from tokenlens.pricing import load_prices
from tokenlens.store import RequestStore

PRICES = load_prices()


@pytest.fixture()
def store(tmp_path):
    s = RequestStore(tmp_path / "test.db")
    yield s
    s.close()


def _run(prompt, cache=None, **kw):
    pipe = Pipeline(PRICES, call_model=mock_call, cache=cache)
    return pipe.complete(prompt, **kw)


def test_save_and_get_round_trip(store):
    result = _run("What is the capital of France?", output_tokens=10)
    store.save(result, "What is the capital of France?", "chat")
    row = store.get(result.request_id)
    assert row is not None
    assert row["status"] == "ok"
    assert row["model"] == result.model
    assert row["prompt"] == "What is the capital of France?"
    assert row["audit_trail"][-1].endswith("CLOSED")
    assert row["verification"]["passed"] is True


def test_review_approve_serve_cached(store):
    cache = SemanticCache()
    cache.put("What is the capital of France?", "Paris.")
    result = _run("What is the capital city of France?", cache=cache)
    assert result.status == "needs_human_review"
    assert result.pending_action == "serve_cached"
    assert result.response == "Paris."
    store.save(result, "What is the capital city of France?", "chat")
    assert len(store.review_queue()) == 1
    updated = store.apply_review(
        result.request_id, decision="approve", reviewer="sharat", note="same question"
    )
    assert updated["status"] == "cached"
    assert updated["saved_usd"] == updated["estimated_cost_usd"]
    assert updated["review_decision"] == "approved"
    assert updated["reviewed_by"] == "sharat"
    assert store.review_queue() == []
    with pytest.raises(ValueError):
        store.apply_review(result.request_id, decision="approve", reviewer="sharat")


def test_review_approve_record_spend(store, monkeypatch):
    from tokenlens import pipeline as pipeline_module

    real_cost = pipeline_module.cost_decimal
    calls = {"n": 0}

    def flaky_cost(*args, **kwargs):
        # First call (guard estimate) is honest; the second call
        # (post-call recompute) inflates the cost by a dollar, so
        # verification fails on cost_math (tolerance is $0.01).
        calls["n"] += 1
        value = real_cost(*args, **kwargs)
        return value + Decimal("1.00") if calls["n"] == 2 else value

    monkeypatch.setattr(pipeline_module, "cost_decimal", flaky_cost)
    result = _run("Summarize this contract.", output_tokens=50)
    assert result.status == "needs_human_review"
    assert result.pending_action == "record_spend"
    assert result.response is not None
    store.save(result, "Summarize this contract.", "chat")
    updated = store.apply_review(result.request_id, decision="approve", reviewer="sharat")
    assert updated["status"] == "ok"
    assert updated["cost_usd"] == str(result.cost_usd)
    assert updated["review_decision"] == "approved"


def test_review_deny_closes_without_proceeding(store):
    cache = SemanticCache()
    cache.put("What is the capital of France?", "Paris.")
    result = _run("What is the capital city of France?", cache=cache)
    store.save(result, "What is the capital city of France?", "chat")
    updated = store.apply_review(
        result.request_id, decision="deny", reviewer="sharat", note="different question"
    )
    assert updated["status"] == "needs_human_review"
    assert updated["review_decision"] == "denied"
    assert updated["cost_usd"] == "0"
    assert store.review_queue() == []


def test_review_unknown_request_returns_none(store):
    assert store.apply_review("req_does_not_exist", decision="approve", reviewer="x") is None


def test_metrics_and_prometheus(store):
    store.save(_run("What is the capital of France?", output_tokens=10), "prompt a", "chat")
    store.save(_run("Summarize this contract.", output_tokens=10), "prompt b", "chat")
    m = store.metrics()
    assert m["total_requests"] == 2
    assert m["by_status"]["ok"] == 2
    assert m["reviews_pending"] == 0
    text = store.prometheus()
    assert 'tokenlens_requests_total{status="ok"} 2' in text
    assert "tokenlens_reviews_pending 0" in text
