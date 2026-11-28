import pytest

from tokenlens import (
    BudgetExceeded,
    NeedsHumanReview,
    TokenSaver,
    fit_context,
    save_tokens,
)
from tokenlens.cache import SemanticCache
from tokenlens.tokenizer import approx_tokens

PRICES = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.6},
    "claude-sonnet": {"input": 3.0, "output": 15.0},
}


def test_saver_caches_repeat_call():
    calls = {"n": 0}

    def llm(prompt, model, max_tokens):
        calls["n"] += 1
        return "answer"

    saver = TokenSaver(llm, prices=PRICES, threshold=0.9)
    saver("what is the capital of france", task="chat")
    saver("what is the capital of france", task="chat")
    assert calls["n"] == 1  # second served from cache
    assert saver.stats()["cache_hits"] == 1


def test_saver_accepts_simple_one_arg_function():
    def llm(prompt):
        return "ok"

    saver = TokenSaver(llm, prices=PRICES)
    assert saver("hello", task="chat") == "ok"


def test_budget_block_raises():
    def llm(prompt, model, max_tokens):
        return "x"

    saver = TokenSaver(
        llm, prices=PRICES, default_model="claude-sonnet", optimize=False, per_request_limit=0.0
    )
    with pytest.raises(BudgetExceeded):
        saver("an expensive prompt", task="chat", output_tokens=1000)


def test_decorator_form_works():
    @save_tokens(prices=PRICES, threshold=0.9)
    def llm(prompt, model, max_tokens):
        return "hi"

    assert llm("hey there", task="chat") == "hi"
    assert llm.saver.stats()["calls"] == 1


def test_decorator_positional_model_reaches_function():
    seen = {}

    @save_tokens(prices=PRICES, use_cache=False, optimize=False)
    def llm(prompt, model, max_tokens):
        seen["model"] = model
        return "hi"

    llm("hello", "gpt-4o-mini", 500)
    assert seen["model"] == "gpt-4o-mini"


def test_decorator_keyword_form_still_works():
    seen = {}

    @save_tokens(prices=PRICES, use_cache=False, optimize=False)
    def llm(prompt, model, max_tokens):
        seen["model"] = model
        return "hi"

    assert llm("hello", task="chat") == "hi"
    assert seen["model"] == "claude-sonnet"  # default model, unchanged


def test_saver_complete_model_override_beats_routing():
    seen = {}

    def llm(prompt, model, max_tokens):
        seen["model"] = model
        return "ok"

    saver = TokenSaver(llm, prices=PRICES, use_cache=False)
    # task "chat" would route to claude-sonnet (mid tier of two models); the override wins
    r = saver.complete("hello", task="chat", model="gpt-4o-mini")
    assert seen["model"] == "gpt-4o-mini"
    assert r.model == "gpt-4o-mini"
    assert r.status == "ok"


def test_ambiguous_cache_raises_needs_human_review():
    def llm(prompt, model, max_tokens):
        return "Paris"

    cache = SemanticCache(threshold=0.92)
    cache.put("What is the capital of France?", "Paris")
    saver = TokenSaver(llm, prices=PRICES, cache=cache)
    with pytest.raises(NeedsHumanReview):
        saver("What is the capital city of France?", task="chat")


def test_fit_context_shrinks_long_text():
    long = "word " * 1000
    fitted, trimmed = fit_context(long, max_tokens=100, method="approx")
    assert trimmed and approx_tokens(fitted) <= 160  # near budget (+marker slack)


def test_fit_context_leaves_short_text():
    fitted, trimmed = fit_context("short text", max_tokens=100, method="approx")
    assert not trimmed and fitted == "short text"
