"""Deterministic verification rules: cost math, token counts, ledger, cache band."""

from __future__ import annotations

from decimal import Decimal

import pytest

from tokenlens.models import RequestRecord
from tokenlens.tokenizer import approx_tokens
from tokenlens.verification import (
    check_cache_band,
    check_cost_math,
    check_ledger_sum,
    check_token_count,
    verify_request,
)

PRICES = {"test-model": {"input": 1.0, "output": 2.0}}  # USD per 1M tokens


def _record(**overrides) -> RequestRecord:
    base = {
        "request_id": "r-1",
        "model": "test-model",
        "text": "Summarize this contract in plain English.",
        "input_tokens": 10,
        "output_tokens": 5,
        "recorded_cost_usd": Decimal("0.00002"),  # 10/1e6*1 + 5/1e6*2
    }
    base.update(overrides)
    return RequestRecord(**base)


def test_cost_math_passes_on_exact_recomputation() -> None:
    assert check_cost_math(_record(), PRICES).passed


def test_cost_math_fails_on_wrong_recorded_cost() -> None:
    check = check_cost_math(_record(recorded_cost_usd=Decimal("0.05")), PRICES)
    assert not check.passed
    assert check.failure_kind == "integrity"
    assert "recomputed 0.00002" in check.details


def test_cost_math_fails_without_recorded_cost() -> None:
    check = check_cost_math(_record(recorded_cost_usd=None), PRICES)
    assert not check.passed
    assert check.failure_kind == "integrity"


def test_cost_math_fails_on_unknown_model() -> None:
    check = check_cost_math(_record(model="no-such-model"), PRICES)
    assert not check.passed
    assert "Unknown model" in check.details


def test_token_count_passes_within_approx_band() -> None:
    text = "Summarize this contract in plain English."
    record = _record(text=text, input_tokens=approx_tokens(text))
    assert check_token_count(record, method="auto").passed


def test_token_count_fails_when_wildly_off() -> None:
    check = check_token_count(_record(input_tokens=100_000), method="auto")
    assert not check.passed
    assert check.failure_kind == "integrity"


def test_token_count_unverifiable_without_text() -> None:
    check = check_token_count(_record(text=None), method="auto")
    assert not check.passed
    assert check.failure_kind == "ambiguity"


def test_token_count_exact_when_tiktoken_available() -> None:
    pytest.importorskip("tiktoken")
    from tokenlens.tokenizer import count_tokens

    text = "Summarize this contract in plain English."
    counted, _ = count_tokens(text, method="tiktoken")
    assert check_token_count(_record(text=text, input_tokens=counted), method="tiktoken").passed
    assert not check_token_count(
        _record(text=text, input_tokens=counted + 50), method="tiktoken"
    ).passed


def test_ledger_sum() -> None:
    assert check_ledger_sum([Decimal("0.10"), Decimal("0.20")], Decimal("0.30")).passed
    check = check_ledger_sum([Decimal("0.10"), Decimal("0.20")], Decimal("0.99"))
    assert not check.passed
    assert check.failure_kind == "policy"


def test_cache_band() -> None:
    assert check_cache_band(0.95).passed  # clean hit
    assert check_cache_band(0.50).passed  # clean miss
    ambiguous = check_cache_band(0.90)  # in [0.87, 0.92)
    assert not ambiguous.passed
    assert ambiguous.failure_kind == "ambiguity"


def test_verify_request_end_to_end() -> None:
    text = "Summarize this contract in plain English."
    record = _record(
        text=text,
        input_tokens=approx_tokens(text),
        recorded_cost_usd=Decimal("0.00002"),
    )
    # input_tokens changed, so recompute the expected cost for the record
    from tokenlens.verification.rules import _cost_usd

    record.recorded_cost_usd = _cost_usd(
        record.input_tokens or 0, record.output_tokens, record.model, PRICES
    )
    result = verify_request(record, PRICES, method="auto", similarity=0.5)
    assert result.passed
    assert result.failed_checks == []
    bad = verify_request(
        _record(recorded_cost_usd=Decimal("9.99"), input_tokens=100_000),
        PRICES,
        method="auto",
    )
    assert not bad.passed
    assert {c.check_id for c in bad.failed_checks} == {"cost_math", "token_count"}
