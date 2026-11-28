"""Route a scored request to a model tier.

Tiers come from the price ranking in prices.json (cheapest / middle /
priciest), never hard-coded model names. The legacy ``optimizer.route``
is the cheap-tier primitive; this module adds the score thresholds
that decide when cheap is no longer adequate.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..optimizer import _price_tiers
from ..optimizer import route as cheapest_adequate


@dataclass
class RouteDecision:
    model: str
    tier: str  # "low" | "mid" | "high"
    complexity: float
    reason: str


def route_for_request(
    *,
    task: str,
    prices: dict[str, dict[str, float]],
    input_tokens: int,
    output_tokens: int,
    complexity: float,
    mid_threshold: float = 0.4,
    high_threshold: float = 0.7,
) -> RouteDecision:
    """Pick a model for a scored request.

    complexity < mid   -> cheapest adequate model (legacy route)
    mid <= c < high    -> middle tier by price
    complexity >= high -> most capable (priciest) model
    """
    tiers = _price_tiers(prices)
    if complexity >= high_threshold:
        return RouteDecision(
            model=tiers["high"],
            tier="high",
            complexity=complexity,
            reason=f"complexity {complexity:.2f} >= {high_threshold}: most capable model",
        )
    if complexity >= mid_threshold:
        return RouteDecision(
            model=tiers["mid"],
            tier="mid",
            complexity=complexity,
            reason=f"complexity {complexity:.2f} in [{mid_threshold}, {high_threshold}): mid tier",
        )
    model, legacy_reason = cheapest_adequate(task, prices, input_tokens=input_tokens)
    return RouteDecision(
        model=model,
        tier="low",
        complexity=complexity,
        reason=f"complexity {complexity:.2f} < {mid_threshold}: {legacy_reason}",
    )
