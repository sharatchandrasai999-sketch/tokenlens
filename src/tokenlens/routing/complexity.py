"""Complexity score for one request: 0.0 (trivial) to 1.0 (hard).

The score is a sum of small, named contributions, clamped to [0, 1].
Nothing here calls a model; it is arithmetic over the request's own
shape, so the benchmark can reproduce it exactly.
"""

from __future__ import annotations

_TASK_BASE = {
    "classify": 0.1,
    "extract": 0.1,
    "tag": 0.1,
    "summarize": 0.4,
    "translate": 0.4,
    "chat": 0.5,
    "reason": 0.7,
    "code": 0.7,
}


def complexity_score(
    *,
    task: str,
    input_tokens: int,
    output_tokens: int,
    cache_similarity: float | None = None,
    ambiguous_band: tuple[float, float] = (0.87, 0.92),
    token_method: str = "approx",
) -> float:
    """Score a request's complexity.

    - task base: classify/extract 0.1, summarize 0.4, chat 0.5, code/reason 0.7
    - +0.20 when input exceeds 4,000 tokens, +0.10 over 1,000
    - +0.10 when the output cap exceeds 800 tokens (more at stake)
    - +0.15 when a cache similarity sits in the ambiguous band
    - +0.05 when the count came from the approx estimator, not tiktoken
    """
    score = _TASK_BASE.get(task, 0.4)
    if input_tokens > 4000:
        score += 0.20
    elif input_tokens > 1000:
        score += 0.10
    if output_tokens > 800:
        score += 0.10
    if cache_similarity is not None and ambiguous_band[0] <= cache_similarity < ambiguous_band[1]:
        score += 0.15
    if token_method != "tiktoken":
        score += 0.05
    return min(1.0, max(0.0, score))
