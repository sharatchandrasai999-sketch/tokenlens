"""Complexity scoring and tier routing."""

from __future__ import annotations

import pytest

from tokenlens.routing import complexity_score, route_for_request

PRICES = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "claude-sonnet": {"input": 3.0, "output": 15.0},
    "claude-opus": {"input": 15.0, "output": 75.0},
}


def test_classify_is_simple_code_is_complex():
    simple = complexity_score(task="classify", input_tokens=10, output_tokens=5)
    hard = complexity_score(task="code", input_tokens=100, output_tokens=400)
    assert simple < 0.4
    assert hard >= 0.7


def test_long_input_bumps_complexity():
    short = complexity_score(task="classify", input_tokens=10, output_tokens=5)
    long = complexity_score(task="classify", input_tokens=5000, output_tokens=5)
    assert long > short
    assert long == pytest.approx(0.35)  # 0.1 base + 0.2 long input + 0.05 approx


def test_ambiguous_similarity_bumps_complexity():
    plain = complexity_score(task="chat", input_tokens=10, output_tokens=5)
    ambiguous = complexity_score(
        task="chat", input_tokens=10, output_tokens=5, cache_similarity=0.89
    )
    assert ambiguous == plain + 0.15


def test_router_picks_tier_by_score():
    low = route_for_request(
        task="classify", prices=PRICES, input_tokens=10, output_tokens=5, complexity=0.2
    )
    assert low.model == "gpt-4o-mini" and low.tier == "low"
    mid = route_for_request(
        task="chat", prices=PRICES, input_tokens=10, output_tokens=5, complexity=0.55
    )
    assert mid.model == "claude-sonnet" and mid.tier == "mid"
    high = route_for_request(
        task="code", prices=PRICES, input_tokens=100, output_tokens=400, complexity=0.9
    )
    assert high.model == "claude-opus" and high.tier == "high"
    assert "complexity" in low.reason and "complexity" in high.reason


def test_router_boundaries():
    assert (
        route_for_request(
            task="chat", prices=PRICES, input_tokens=10, output_tokens=5, complexity=0.4
        ).tier
        == "mid"
    )
    assert (
        route_for_request(
            task="chat", prices=PRICES, input_tokens=10, output_tokens=5, complexity=0.7
        ).tier
        == "high"
    )
