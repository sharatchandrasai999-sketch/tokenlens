from decimal import Decimal

from tokenlens.cache import SemanticCache
from tokenlens.pipeline import Pipeline, mock_call

PRICES = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "claude-sonnet": {"input": 3.0, "output": 15.0},
}


def _counting_caller():
    state = {"n": 0}

    def call(prompt, model, max_tokens):
        state["n"] += 1
        return f"answer {state['n']}", 5

    return call, state


def test_miss_calls_model_then_hit_does_not():
    call, state = _counting_caller()
    pipe = Pipeline(PRICES, call_model=call, cache=SemanticCache(threshold=0.9))
    r1 = pipe.complete("what is the capital of france", task="chat")
    assert r1.cache_hit is False and state["n"] == 1
    assert r1.status == "ok"
    assert r1.cost_usd > 0
    assert isinstance(r1.cost_usd, Decimal)
    r2 = pipe.complete("what is the capital of france", task="chat")
    assert r2.cache_hit is True and state["n"] == 1  # NOT called again
    assert r2.status == "cached"
    assert r2.saved_usd > 0
    assert r2.audit_trail[-1].endswith("CLOSED")


def test_guard_blocks_and_skips_call():
    call, state = _counting_caller()
    pipe = Pipeline(
        PRICES,
        default_model="claude-sonnet",
        call_model=call,
        optimize=False,
        per_request_limit=0.0,
    )
    r = pipe.complete("a very expensive long prompt", task="chat", output_tokens=1000)
    assert r.status == "blocked" and state["n"] == 0  # never called the model
    assert r.reason
    assert r.audit_trail[-1].endswith("CLOSED")


def test_stats_accumulate():
    call, _ = _counting_caller()
    pipe = Pipeline(PRICES, call_model=call, cache=SemanticCache(threshold=0.9))
    pipe.complete("hello there", task="chat")
    pipe.complete("hello there", task="chat")
    s = pipe.stats()
    assert s["calls"] == 2 and s["cache_hits"] == 1 and s["total_saved"] > 0
    assert s["latency_p50_ms"] > 0 and s["latency_p95_ms"] >= s["latency_p50_ms"]


def test_ambiguous_cache_similarity_goes_to_review():
    # TL-053 pair: stored "What is the capital of France?", query is a
    # near-duplicate at similarity 0.894, inside the ambiguous band.
    cache = SemanticCache(threshold=0.92)
    cache.put("What is the capital of France?", "Paris")
    pipe = Pipeline(PRICES, call_model=mock_call, cache=cache)
    result = pipe.complete("What is the capital city of France?", task="chat")
    assert result.status == "needs_human_review"
    assert "ambiguous band" in result.reason
    assert "NEEDS_HUMAN_REVIEW" in result.audit_trail[-1]


def test_unknown_pinned_model_goes_to_review():
    call, state = _counting_caller()
    pipe = Pipeline(PRICES, call_model=call, optimize=False)
    result = pipe.complete("hello", task="chat", model="no-such-model")
    assert result.status == "needs_human_review"
    assert state["n"] == 0  # never called the model


def test_post_call_verification_failure_goes_to_review(monkeypatch):
    from tokenlens import pipeline as pipeline_module

    call, state = _counting_caller()
    pipe = Pipeline(PRICES, call_model=call)
    # Break the cost recomputation so the post-call check fails.
    monkeypatch.setattr(
        pipeline_module,
        "cost_decimal",
        lambda *a, **k: Decimal("999.00"),
    )
    result = pipe.complete("hello there", task="chat")
    assert result.status == "needs_human_review"
    assert result.verification is not None
    assert not result.verification.passed
    assert state["n"] == 1  # the call happened; the spend was not trusted


def test_complex_task_routes_to_capable_model():
    seen = {}

    def call(prompt, model, max_tokens):
        seen["model"] = model
        return "ok", 10

    pipe = Pipeline(PRICES, call_model=call)
    result = pipe.complete("explain this code", task="code")
    assert result.complexity is not None and result.complexity >= 0.7
    assert seen["model"] == "claude-sonnet"  # priciest of the two test models
    assert result.status == "ok"


def test_ambiguous_review_carries_candidate_answer_and_pending_action():
    cache = SemanticCache()
    cache.put("What is the capital of France?", "Paris.")
    pipe = Pipeline(PRICES, call_model=mock_call, cache=cache)
    result = pipe.complete("What is the capital city of France?")
    assert result.status == "needs_human_review"
    assert result.pending_action == "serve_cached"
    assert result.response == "Paris."
    assert result.estimated_cost_usd > 0


def test_post_call_review_carries_response_and_record_spend(monkeypatch):
    from tokenlens import pipeline as pipeline_module

    real_cost = pipeline_module.cost_decimal
    calls = {"n": 0}

    def flaky_cost(*args, **kwargs):
        calls["n"] += 1
        value = real_cost(*args, **kwargs)
        return value + Decimal("1.00") if calls["n"] == 2 else value

    monkeypatch.setattr(pipeline_module, "cost_decimal", flaky_cost)
    pipe = Pipeline(PRICES, call_model=mock_call)
    result = pipe.complete("Summarize this contract.", output_tokens=50)
    assert result.status == "needs_human_review"
    assert result.pending_action == "record_spend"
    assert result.response is not None
    assert result.cost_usd > 0


def test_unknown_model_review_has_no_pending_action():
    pipe = Pipeline(PRICES, call_model=mock_call)
    result = pipe.complete("Hello", model="not-a-model")
    assert result.status == "needs_human_review"
    assert result.pending_action is None
