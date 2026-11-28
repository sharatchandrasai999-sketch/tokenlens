"""Pydantic schemas: Decimal money, validated boundaries."""

from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from tokenlens.models import (
    CostBreakdown,
    GuardDecision,
    PipelineResult,
    RequestRecord,
)


def test_money_is_decimal_not_float() -> None:
    breakdown = CostBreakdown(
        model="test-model",
        input_tokens=1000,
        output_tokens=500,
        input_cost_usd=Decimal("0.001"),
        output_cost_usd=Decimal("0.001"),
        total_cost_usd=Decimal("0.002"),
    )
    assert isinstance(breakdown.total_cost_usd, Decimal)
    assert breakdown.total_cost_usd == Decimal("0.002")


def test_negative_cost_rejected() -> None:
    with pytest.raises(ValidationError):
        CostBreakdown(
            model="m",
            input_tokens=0,
            output_tokens=0,
            input_cost_usd=Decimal("-0.01"),
            output_cost_usd=Decimal("0"),
            total_cost_usd=Decimal("0"),
        )


def test_guard_decision_only_allows_known_values() -> None:
    assert GuardDecision(decision="BLOCK", reason="over limit").decision == "BLOCK"
    with pytest.raises(ValidationError):
        GuardDecision(decision="MAYBE", reason="?")


def test_request_record_defaults() -> None:
    record = RequestRecord(request_id="r-1", model="gpt-4o-mini", text="hi")
    assert record.tag == "chat"
    assert record.output_tokens == 0
    assert record.recorded_cost_usd is None


def test_pipeline_result_carries_audit_trail() -> None:
    result = PipelineResult(
        request_id="r-1",
        status="cached",
        model="gpt-4o-mini",
        input_tokens=9,
        output_tokens=0,
        cost_usd=Decimal("0"),
        saved_usd=Decimal("0.0001"),
        cache_hit=True,
        cache_similarity=0.98,
        guard=GuardDecision(decision="OK", reason="within budget"),
        audit_trail=["r-1: RECEIVED", "r-1: CACHED"],
    )
    assert result.status == "cached"
    assert result.audit_trail[-1] == "r-1: CACHED"
