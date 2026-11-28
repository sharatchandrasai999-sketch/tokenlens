"""Pydantic v2 schemas for TokenLens.

These are the shapes that cross boundaries: a request log line, a cost
estimate, a guard decision, a pipeline result, a verification verdict.
Phase 1 defines them and tests them; Phase 3 wires the pipeline and
CLI to return them instead of bare dicts.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field


class CostBreakdown(BaseModel):
    model: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    input_cost_usd: Decimal = Field(ge=0)
    output_cost_usd: Decimal = Field(ge=0)
    total_cost_usd: Decimal = Field(ge=0)


class GuardDecision(BaseModel):
    decision: Literal["OK", "WARN", "BLOCK"]
    reason: str


class RequestRecord(BaseModel):
    """One LLM request, as recorded in a log or submitted to the pipeline.

    Either ``text`` (tokens counted from it) or ``input_tokens`` (taken
    as recorded) must be present; ``recorded_cost_usd`` is what the
    caller claims the request cost, and the verifier re-derives it.
    """

    request_id: str
    tag: str = "chat"
    model: str
    text: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    recorded_cost_usd: Decimal | None = Field(default=None, ge=0)


class VerificationCheck(BaseModel):
    check_id: str
    passed: bool
    failure_kind: Literal["integrity", "policy", "ambiguity"] | None = None
    details: str = ""


class VerificationResult(BaseModel):
    request_id: str
    passed: bool
    checks: list[VerificationCheck] = Field(default_factory=list)

    @property
    def failed_checks(self) -> list[VerificationCheck]:
        return [c for c in self.checks if not c.passed]


class PipelineResult(BaseModel):
    request_id: str
    status: Literal["ok", "blocked", "cached", "needs_human_review"]
    model: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: Decimal = Field(default=Decimal("0"), ge=0)
    saved_usd: Decimal = Field(default=Decimal("0"), ge=0)
    cache_hit: bool = False
    cache_similarity: float | None = None
    guard: GuardDecision
    response: str | None = None
    reason: str = ""
    complexity: float | None = None
    latency_ms: float = 0.0
    estimated_cost_usd: Decimal = Field(default=Decimal("0"), ge=0)
    pending_action: Literal["serve_cached", "record_spend"] | None = None
    verification: VerificationResult | None = None
    audit_trail: list[str] = Field(default_factory=list)
