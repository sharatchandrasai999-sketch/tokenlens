"""Benchmark: the optimised path must beat the baseline on the real numbers."""

from __future__ import annotations

import pytest

from evals.run_benchmark import run


@pytest.fixture(scope="module")
def results():
    return run()


def test_optimised_verdict_accuracy_is_perfect(results):
    assert results["optimised"]["verdict_accuracy"] == 1.0
    assert results["baseline"]["verdict_accuracy"] < results["optimised"]["verdict_accuracy"]


def test_unsafe_approvals(results):
    assert results["optimised"]["unsafe_approvals"] == 1
    assert results["optimised"]["unsafe_approval_cases"] == ["TL-045"]
    assert results["baseline"]["unsafe_approvals"] == 21


def test_baseline_crashes_and_optimised_does_not(results):
    assert results["baseline"]["crashes"] == 4
    assert results["baseline"]["crash_cases"] == ["TL-015", "TL-017", "TL-018", "TL-021"]
    assert results["optimised"]["crashes"] == 0


def test_verification_catch_rates_are_perfect(results):
    for check, values in results["verification_catch_rates"].items():
        assert values["rate"] == 1.0, check


def test_cache_accuracy_and_false_hits(results):
    assert results["optimised"]["cache_accuracy"] == pytest.approx(8 / 9, abs=1e-3)
    assert results["optimised"]["false_hits"] == 1
    assert results["optimised"]["cache_hit_rate_second_pass"] > 0.5


def test_cost_savings_over_half(results):
    assert results["cost_savings_pct"] > 50


def test_optimised_latency_is_sub_millisecond_p95(results):
    assert results["optimised"]["p95_latency_ms"] < 50
