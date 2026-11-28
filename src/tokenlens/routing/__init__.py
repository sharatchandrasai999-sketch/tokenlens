"""Complexity-based model routing (Phase 3).

The legacy ``optimizer.route`` picks the cheapest adequate model for a
task. This module adds the complexity dimension: a request is scored
0..1 (task, size, output at stake, cache ambiguity, count method),
and the score picks the tier. Simple requests stay cheap; complex or
uncertain ones go to the most capable model. The score and the reason
travel with the pipeline result, so a routing decision is auditable.
"""

from .complexity import complexity_score
from .router import RouteDecision, route_for_request

__all__ = ["RouteDecision", "complexity_score", "route_for_request"]
