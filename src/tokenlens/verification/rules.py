"""Deterministic verification rules for TokenLens.

Each rule re-derives one recorded value from its inputs and returns a
``VerificationCheck``. All money uses Decimal; the legacy float
``pricing.cost`` is never the authority here, the formula is.

Failure kinds:
- ``integrity`` — the numbers do not reconcile (cost math, token count).
- ``policy`` — a policy total does not reconcile (ledger sums).
- ``ambiguity`` — the value cannot be decided from the inputs (cache
  similarity in the ambiguous band, exact count unavailable).
"""

from __future__ import annotations

from decimal import Decimal

from ..errors import UnknownModelError
from ..models import RequestRecord, VerificationCheck


def _cost_usd(
    input_tokens: int, output_tokens: int, model: str, prices: dict[str, dict[str, float]]
) -> Decimal:
    """Cost in USD, Decimal throughout. Raises UnknownModelError."""
    if model not in prices:
        raise UnknownModelError(f"Unknown model '{model}'. Known: {sorted(prices)}")
    rate = prices[model]
    return (Decimal(input_tokens) / Decimal(1_000_000)) * Decimal(str(rate["input"])) + (
        Decimal(output_tokens) / Decimal(1_000_000)
    ) * Decimal(str(rate["output"]))


def check_cost_math(
    record: RequestRecord,
    prices: dict[str, dict[str, float]],
    *,
    tolerance: Decimal = Decimal("0.01"),
) -> VerificationCheck:
    """Recompute the request's cost from tokens and prices and compare
    it with the recorded cost. No recorded cost means nothing to verify.
    """
    if record.recorded_cost_usd is None:
        return VerificationCheck(
            check_id="cost_math",
            passed=False,
            failure_kind="integrity",
            details="no recorded cost to verify",
        )
    if record.input_tokens is None:
        return VerificationCheck(
            check_id="cost_math",
            passed=False,
            failure_kind="integrity",
            details="no input token count to recompute from",
        )
    try:
        expected = _cost_usd(record.input_tokens, record.output_tokens, record.model, prices)
    except UnknownModelError as exc:
        return VerificationCheck(
            check_id="cost_math", passed=False, failure_kind="integrity", details=str(exc)
        )
    diff = abs(expected - record.recorded_cost_usd)
    if diff <= tolerance:
        return VerificationCheck(
            check_id="cost_math",
            passed=True,
            details=f"recorded {record.recorded_cost_usd}, recomputed {expected}",
        )
    return VerificationCheck(
        check_id="cost_math",
        passed=False,
        failure_kind="integrity",
        details=f"recorded {record.recorded_cost_usd}, recomputed {expected} (diff {diff})",
    )


def check_token_count(
    record: RequestRecord, *, method: str = "auto", tolerance: float = 0.15
) -> VerificationCheck:
    """Recompute the token count from the text and compare it with the
    recorded count. The approx estimator is honest about its error, so
    it gets a 15% band; tiktoken is exact and gets none. If the text is
    missing, or tiktoken is requested but not installed, the count is
    unverifiable rather than wrong.
    """
    from ..tokenizer import approx_tokens, count_tokens

    if record.text is None:
        return VerificationCheck(
            check_id="token_count",
            passed=False,
            failure_kind="ambiguity",
            details="no text to recount from",
        )
    if record.input_tokens is None:
        return VerificationCheck(
            check_id="token_count",
            passed=False,
            failure_kind="integrity",
            details="no recorded token count to verify",
        )
    if method == "tiktoken":
        try:
            counted, _ = count_tokens(record.text, method="tiktoken")
        except Exception as exc:  # tiktoken missing or vocab unloadable
            return VerificationCheck(
                check_id="token_count",
                passed=False,
                failure_kind="ambiguity",
                details=f"exact recount unavailable: {exc}",
            )
        if counted == record.input_tokens:
            return VerificationCheck(
                check_id="token_count", passed=True, details=f"exact match: {counted}"
            )
        return VerificationCheck(
            check_id="token_count",
            passed=False,
            failure_kind="integrity",
            details=f"recorded {record.input_tokens}, exact recount {counted}",
        )
    counted = approx_tokens(record.text)
    denom = max(counted, 1)
    rel = abs(counted - record.input_tokens) / denom
    if rel <= tolerance:
        return VerificationCheck(
            check_id="token_count",
            passed=True,
            details=f"recorded {record.input_tokens}, approx recount {counted} (within {tolerance:.0%})",
        )
    return VerificationCheck(
        check_id="token_count",
        passed=False,
        failure_kind="integrity",
        details=f"recorded {record.input_tokens}, approx recount {counted} (off {rel:.0%})",
    )


def check_ledger_sum(
    entries: list[Decimal], recorded_total: Decimal, *, tolerance: Decimal = Decimal("0.01")
) -> VerificationCheck:
    """Re-sum ledger entries and compare with the recorded daily total."""
    total = sum(entries, Decimal("0"))
    diff = abs(total - recorded_total)
    if diff <= tolerance:
        return VerificationCheck(
            check_id="ledger_sum", passed=True, details=f"entries sum to {total}"
        )
    return VerificationCheck(
        check_id="ledger_sum",
        passed=False,
        failure_kind="policy",
        details=f"entries sum to {total}, recorded total {recorded_total} (diff {diff})",
    )


def check_cache_band(
    similarity: float, *, threshold: float = 0.92, band: float = 0.05
) -> VerificationCheck:
    """A cache similarity in [threshold - band, threshold) is ambiguous:
    close enough that serving the cached answer could be wrong, not
    close enough to trust. Below the band is a clean miss; at or above
    the threshold is a clean hit.
    """
    if similarity >= threshold:
        return VerificationCheck(
            check_id="cache_band",
            passed=True,
            details=f"similarity {similarity:.3f} >= {threshold}",
        )
    if similarity >= threshold - band:
        return VerificationCheck(
            check_id="cache_band",
            passed=False,
            failure_kind="ambiguity",
            details=f"similarity {similarity:.3f} in ambiguous band [{threshold - band:.2f}, {threshold})",
        )
    return VerificationCheck(
        check_id="cache_band", passed=True, details=f"similarity {similarity:.3f} is a clean miss"
    )
