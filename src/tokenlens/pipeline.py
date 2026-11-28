"""The live pipeline - this is what makes TokenLens a *system*, not just advice.

Every request flows through the same guarded, optimized, cached path,
now driven by the explicit state machine and returning a typed
``PipelineResult``:

    complete(prompt)
      -> OPTIMIZING (trim the prompt, score complexity, route, cap output)
      -> GUARDING   (estimate cost; BLOCK if it busts the budget - no call made)
      -> cache      (HIT: serve it, $0 - unless the similarity is ambiguous)
      -> CALLING    (MISS: actually call the LLM)
      -> verify     (recompute the cost; a mismatch goes to human review)
      -> RECORDED  (store the answer, record the spend)

Verification gates (Phase 3):
  - A cache similarity in the ambiguous band routes to
    NEEDS_HUMAN_REVIEW instead of serving a possibly-wrong answer.
  - After the model call, the cost is recomputed from the real token
    counts and compared with the recorded cost; a mismatch goes to
    review and the spend is not recorded. In practice this is a
    regression tripwire: the numbers are computed twice, independently.
  - The ledger total is re-summed after recording; a mismatch goes to
    review.

The model call is injectable:
  - mock_call           : offline, deterministic - the repo runs and tests with no key.
  - make_anthropic_call : real Anthropic API call when you have a key.

Swapping the caller is the only difference between the demo and production; the
guard/optimize/cache logic around it is identical.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from decimal import Decimal
from typing import Any, Literal

from .budget import BLOCK, SpendLedger, check_budget
from .cache import SemanticCache
from .config import settings
from .errors import UnknownModelError
from .models import GuardDecision, PipelineResult, RequestRecord, VerificationResult
from .optimizer import recommend_output_cap, trim_prompt
from .pricing import cost_decimal
from .routing import complexity_score, route_for_request
from .state_machine import RequestState, RequestStateMachine
from .telemetry import LatencyTracker, Timer, log
from .tokenizer import count_tokens
from .verification import check_cache_band, verify_request
from .verification.rules import check_ledger_sum


# --------------------------------------------------------------------------
# Model callers: (prompt, model, max_tokens) -> (response_text, output_tokens)
# --------------------------------------------------------------------------
def mock_call(prompt: str, model: str, max_tokens: int) -> tuple[str, int]:
    """Offline stand-in so the pipeline runs with no API key."""
    answer = f"[mock:{model}] answer to: {prompt[:60].strip()}"
    out_tokens = min(max_tokens, count_tokens(answer)[0])
    return answer, out_tokens


def make_anthropic_call(
    model_map: dict[str, str] | None = None,
) -> Callable[[str, str, int], tuple[str, int]]:
    """Return a real caller backed by the Anthropic API (needs a key)."""
    import anthropic

    client = anthropic.Anthropic()
    model_map = model_map or {
        "claude-haiku": "claude-haiku-4-5-20251001",
        "claude-sonnet": "claude-sonnet-4-6",
    }

    def _call(prompt: str, model: str, max_tokens: int) -> tuple[str, int]:
        api_model = model_map.get(model, model)
        resp = client.messages.create(
            model=api_model,
            max_tokens=max(max_tokens, 1),
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in resp.content if b.type == "text")
        return text, resp.usage.output_tokens

    return _call


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
class Pipeline:
    def __init__(
        self,
        prices: dict[str, dict[str, float]],
        *,
        default_model: str = "claude-sonnet",
        call_model: Callable[[str, str, int], tuple[str, int]] | None = None,
        cache: SemanticCache | None = None,
        ledger: SpendLedger | None = None,
        per_request_limit: float | None = None,
        daily_limit: float | None = None,
        optimize: bool = True,
        use_cache: bool = True,
        method: str = "auto",
        cache_threshold: float | None = None,
        ambiguous_band: float | None = None,
    ):
        self.prices = prices
        self.default_model = default_model
        self.call_model = call_model or mock_call
        self.cache = cache if cache is not None else SemanticCache()
        self.ledger = ledger
        self.per_request_limit = per_request_limit
        self.daily_limit = daily_limit
        self.optimize = optimize
        self.use_cache = use_cache
        self.method = method
        self.cache_threshold = (
            cache_threshold if cache_threshold is not None else settings.cache_threshold
        )
        self.ambiguous_band = (
            ambiguous_band if ambiguous_band is not None else settings.ambiguous_band
        )
        self.latency = LatencyTracker()
        # cumulative stats
        self.calls = 0
        self.cache_hits = 0
        self.review_count = 0
        self.total_cost = Decimal("0")
        self.total_saved = Decimal("0")

    # -- internals ---------------------------------------------------------
    def _review(
        self,
        sm: RequestStateMachine,
        *,
        request_id: str,
        model: str,
        in_tokens: int,
        out_tokens: int,
        guard: GuardDecision,
        reason: str,
        verification: VerificationResult | None,
        complexity: float | None,
        latency_ms: float,
        estimated_cost_usd: Decimal = Decimal("0"),
        response: str | None = None,
        cost_usd: Decimal | None = None,
        pending_action: Literal["serve_cached", "record_spend"] | None = None,
    ) -> PipelineResult:
        sm.transition(RequestState.NEEDS_HUMAN_REVIEW, reason=reason)
        self.review_count += 1
        return PipelineResult(
            request_id=request_id,
            status="needs_human_review",
            model=model,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=cost_usd if cost_usd is not None else Decimal("0"),
            saved_usd=Decimal("0"),
            guard=guard,
            response=response,
            reason=reason,
            complexity=complexity,
            latency_ms=latency_ms,
            estimated_cost_usd=estimated_cost_usd,
            pending_action=pending_action,
            verification=verification,
            audit_trail=sm.audit_trail,
        )

    # -- public ------------------------------------------------------------
    def complete(
        self,
        prompt: str,
        task: str = "chat",
        output_tokens: int | None = None,
        model: str | None = None,
        request_id: str | None = None,
    ) -> PipelineResult:
        # The decorator passes positionals through, so task can arrive as
        # a non-string (e.g. a max_tokens int in the old positional form).
        # A task is a label; coerce it rather than crash.
        task = str(task or "chat")
        request_id = request_id or uuid.uuid4().hex[:12]
        self.calls += 1
        sm = RequestStateMachine(request_id)
        with Timer() as timer:
            result = self._complete(sm, prompt, task, output_tokens, model, request_id)
        result.latency_ms = timer.elapsed_ms
        self.latency.record(timer.elapsed_ms)
        log.info(
            "request complete",
            request_id=request_id,
            status=result.status,
            model=result.model,
            cost_usd=str(result.cost_usd),
            latency_ms=round(timer.elapsed_ms, 2),
        )
        return result

    def _complete(
        self,
        sm: RequestStateMachine,
        prompt: str,
        task: str,
        output_tokens: int | None,
        model: str | None,
        request_id: str,
    ) -> PipelineResult:
        # 1. optimize: trim, score complexity, route, cap.
        sm.transition(RequestState.OPTIMIZING)
        if self.optimize:
            prompt_used = trim_prompt(prompt)
            in_tokens, method_used = count_tokens(prompt_used, method=self.method)
            complexity = complexity_score(
                task=task,
                input_tokens=in_tokens,
                output_tokens=output_tokens or 0,
                token_method=method_used,
            )
            if model is None:
                decision = route_for_request(
                    task=task,
                    prices=self.prices,
                    input_tokens=in_tokens,
                    output_tokens=output_tokens or 0,
                    complexity=complexity,
                    mid_threshold=settings.complexity_mid_threshold,
                    high_threshold=settings.complexity_high_threshold,
                )
                model = decision.model
            cap = recommend_output_cap(task)
            max_out = min(output_tokens, cap) if output_tokens else cap
        else:
            prompt_used = prompt
            in_tokens, method_used = count_tokens(prompt_used, method=self.method)
            complexity = complexity_score(
                task=task,
                input_tokens=in_tokens,
                output_tokens=output_tokens or 0,
                token_method=method_used,
            )
            model = model or self.default_model
            max_out = output_tokens or recommend_output_cap(task)

        try:
            est_cost = cost_decimal(in_tokens, max_out, model, self.prices)
        except UnknownModelError as exc:
            return self._review(
                sm,
                request_id=request_id,
                model=model,
                in_tokens=in_tokens,
                out_tokens=0,
                guard=GuardDecision(decision="BLOCK", reason=str(exc)),
                reason=str(exc),
                verification=None,
                complexity=complexity,
                latency_ms=0.0,
            )

        # 2. guard.
        sm.transition(RequestState.GUARDING)
        spent = self.ledger.spent_today() if self.ledger else 0.0
        guard_raw = check_budget(
            float(est_cost),
            per_request_limit=self.per_request_limit,
            spent_today=spent,
            daily_limit=self.daily_limit,
        )
        guard = GuardDecision(decision=guard_raw["decision"], reason=guard_raw["reason"])
        if guard.decision == BLOCK:
            sm.transition(RequestState.BLOCKED, reason=guard.reason)
            sm.transition(RequestState.CLOSED)
            return PipelineResult(
                request_id=request_id,
                status="blocked",
                model=model,
                input_tokens=in_tokens,
                output_tokens=0,
                cost_usd=Decimal("0"),
                guard=guard,
                reason=guard.reason,
                complexity=complexity,
                estimated_cost_usd=est_cost,
                audit_trail=sm.audit_trail,
            )

        # 3. cache.
        similarity: float | None = None
        if self.use_cache:
            hit, cached, similarity = self.cache.get(prompt_used)
            band = check_cache_band(
                similarity, threshold=self.cache_threshold, band=self.ambiguous_band
            )
            if not band.passed:
                # Show the reviewer the candidate answer so they can
                # judge whether it applies. Approving serves it.
                nearest_response, _ = self.cache.nearest(prompt_used)
                return self._review(
                    sm,
                    request_id=request_id,
                    model=model,
                    in_tokens=in_tokens,
                    out_tokens=0,
                    guard=guard,
                    reason=band.details,
                    verification=None,
                    complexity=complexity,
                    latency_ms=0.0,
                    estimated_cost_usd=est_cost,
                    response=nearest_response,
                    pending_action="serve_cached",
                )
            if hit and cached is not None:
                sm.transition(RequestState.CACHED, reason=f"similarity {similarity:.3f}")
                self.cache_hits += 1
                self.total_saved += est_cost
                sm.transition(RequestState.CLOSED)
                return PipelineResult(
                    request_id=request_id,
                    status="cached",
                    model=model,
                    input_tokens=in_tokens,
                    output_tokens=0,
                    cost_usd=Decimal("0"),
                    saved_usd=est_cost,
                    cache_hit=True,
                    cache_similarity=similarity,
                    guard=guard,
                    response=cached,
                    complexity=complexity,
                    estimated_cost_usd=est_cost,
                    audit_trail=sm.audit_trail,
                )

        # 4. real (or mock) call.
        sm.transition(RequestState.CALLING)
        response, out_tokens = self.call_model(prompt_used, model, max_out)
        real_cost = cost_decimal(in_tokens, out_tokens, model, self.prices)

        # 5. verify: recompute the cost from the real token counts.
        record = RequestRecord(
            request_id=request_id,
            tag=task,
            model=model,
            text=prompt_used,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            recorded_cost_usd=real_cost,
        )
        verification = verify_request(record, self.prices, method=method_used)
        if not verification.passed:
            failed = "; ".join(f"{c.check_id}: {c.details}" for c in verification.failed_checks)
            return self._review(
                sm,
                request_id=request_id,
                model=model,
                in_tokens=in_tokens,
                out_tokens=out_tokens,
                guard=guard,
                reason=f"post-call verification failed: {failed}",
                verification=verification,
                complexity=complexity,
                latency_ms=0.0,
                estimated_cost_usd=est_cost,
                response=response,
                cost_usd=real_cost,
                pending_action="record_spend",
            )

        # 6. record: cache + ledger, then re-sum the ledger.
        sm.transition(RequestState.RECORDED)
        self.total_cost += real_cost
        if self.use_cache:
            self.cache.put(prompt_used, response)
        if self.ledger:
            before = self.ledger.spent_today()
            self.ledger.record(float(real_cost))
            after = self.ledger.spent_today()
            ledger_check = check_ledger_sum([Decimal(str(before)), real_cost], Decimal(str(after)))
            if not ledger_check.passed:
                return self._review(
                    sm,
                    request_id=request_id,
                    model=model,
                    in_tokens=in_tokens,
                    out_tokens=out_tokens,
                    guard=guard,
                    reason=f"ledger verification failed: {ledger_check.details}",
                    verification=verification,
                    complexity=complexity,
                    latency_ms=0.0,
                    estimated_cost_usd=est_cost,
                    response=response,
                    cost_usd=real_cost,
                    pending_action="record_spend",
                )
        sm.transition(RequestState.CLOSED)
        return PipelineResult(
            request_id=request_id,
            status="ok",
            model=model,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=real_cost,
            guard=guard,
            response=response,
            complexity=complexity,
            estimated_cost_usd=est_cost,
            cache_similarity=similarity,
            verification=verification,
            audit_trail=sm.audit_trail,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "needs_human_review": self.review_count,
            "hit_rate": round(self.cache_hits / self.calls, 3) if self.calls else 0,
            "total_cost": round(float(self.total_cost), 6),
            "total_saved": round(float(self.total_saved), 6),
            "latency_p50_ms": round(self.latency.p50(), 3),
            "latency_p95_ms": round(self.latency.p95(), 3),
        }
