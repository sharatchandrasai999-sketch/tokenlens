"""Deterministic verification (Phase 1).

Pure rule functions that re-derive a recorded value from its inputs
and say whether it matches. No LLM, no network, no guessing: a recorded
cost is recomputed from tokens and prices, a recorded token count is
recomputed from the text, a ledger total is re-summed. Anything that
fails is evidence, not an exception to swallow.
"""

from .engine import verify_request
from .rules import (
    check_cache_band,
    check_cost_math,
    check_ledger_sum,
    check_token_count,
)

__all__ = [
    "check_cache_band",
    "check_cost_math",
    "check_ledger_sum",
    "check_token_count",
    "verify_request",
]
