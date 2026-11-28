"""Verification engine: run every applicable rule on one request."""

from __future__ import annotations

from decimal import Decimal

from ..config import settings
from ..models import RequestRecord, VerificationResult
from .rules import check_cache_band, check_cost_math, check_token_count


def verify_request(
    record: RequestRecord,
    prices: dict[str, dict[str, float]],
    *,
    method: str = "auto",
    similarity: float | None = None,
) -> VerificationResult:
    """Run the cost-math and token-count checks on a request, plus the
    cache-band check when a similarity is supplied. Passes only when
    every check passes; any failure kind is carried on the check.
    """
    checks = [
        check_cost_math(record, prices, tolerance=Decimal(str(settings.cost_tolerance_usd))),
        check_token_count(record, method=method, tolerance=settings.approx_token_tolerance),
    ]
    if similarity is not None:
        checks.append(
            check_cache_band(
                similarity,
                threshold=settings.cache_threshold,
                band=settings.ambiguous_band,
            )
        )
    return VerificationResult(
        request_id=record.request_id,
        passed=all(c.passed for c in checks),
        checks=checks,
    )
