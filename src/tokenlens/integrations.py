"""Drop-in token saver for your own LLM code.

Point it at the function you already use to call your model, and every call now
gets optimized (trimmed prompt, right-sized model, capped output), budget-guarded,
and cached - automatically.

Two ways to use it:

    # 1) wrap an existing call
    from tokenlens import TokenSaver

    def my_llm(prompt, model, max_tokens):
        ...  # your real Anthropic/OpenAI call -> returns the answer string
        return answer

    saver = TokenSaver(my_llm, default_model="claude-sonnet",
                       per_request_limit=0.05)
    answer = saver("Summarize this contract.", task="summarize")
    print(saver.stats())   # calls, cache hits, total saved

    # 2) decorator
    from tokenlens import save_tokens

    @save_tokens(default_model="claude-sonnet", per_request_limit=0.05)
    def my_llm(prompt, model, max_tokens):
        return answer

    answer = my_llm("Summarize this contract.", task="summarize")

Your function can take (prompt), (prompt, model) or (prompt, model, max_tokens) -
whatever it already takes. Return a string, or a (string, output_tokens) tuple if
you want exact output-token accounting.
"""

from __future__ import annotations

import inspect
from functools import wraps

from .models import PipelineResult
from .pipeline import Pipeline
from .pricing import load_prices
from .tokenizer import count_tokens


class BudgetExceeded(Exception):
    """Raised by the simple call form when the guard blocks a request."""


class NeedsHumanReview(Exception):
    """Raised by the simple call form when a request lands in
    NEEDS_HUMAN_REVIEW (ambiguous cache similarity, or post-call
    verification failure). There is no answer string to return, so the
    caller must handle it; the reason names the failing check.
    """


def _adapt(user_call):
    """Turn a flexible user function into pipeline's (prompt, model, max_tokens)
    -> (text, output_tokens) shape."""
    n_params = len(inspect.signature(user_call).parameters)

    def call_model(prompt, model, max_tokens):
        if n_params >= 3:
            out = user_call(prompt, model, max_tokens)
        elif n_params == 2:
            out = user_call(prompt, model)
        else:
            out = user_call(prompt)
        if isinstance(out, tuple):
            return out  # (text, output_tokens)
        return out, count_tokens(out)[0]  # estimate output tokens from text

    return call_model


class TokenSaver:
    def __init__(
        self,
        call,
        *,
        prices: dict | None = None,
        default_model: str = "claude-sonnet",
        task: str = "chat",
        optimize: bool = True,
        use_cache: bool = True,
        cache_path: str | None = None,
        cache=None,
        threshold: float = 0.92,
        per_request_limit: float | None = None,
        daily_limit: float | None = None,
        method: str = "auto",
    ):
        from .cache import SemanticCache

        self.default_task = task
        self._pipe = Pipeline(
            prices or load_prices(),
            default_model=default_model,
            call_model=_adapt(call),
            cache=cache
            if cache is not None
            else SemanticCache(threshold=threshold, store_path=cache_path),
            per_request_limit=per_request_limit,
            daily_limit=daily_limit,
            optimize=optimize,
            use_cache=use_cache,
            method=method,
        )

    def complete(
        self,
        prompt: str,
        task: str | None = None,
        output_tokens: int | None = None,
        model: str | None = None,
    ) -> PipelineResult:
        """Full typed result (status, response, cache_hit, cost, saved, ...).

        Pass model=... to pin one model for this call instead of the routed
        (or default) one - the same model reaches your wrapped function.
        """
        return self._pipe.complete(
            prompt, task=task or self.default_task, output_tokens=output_tokens, model=model
        )

    def __call__(
        self,
        prompt: str,
        task: str | None = None,
        output_tokens: int | None = None,
        model: str | None = None,
    ) -> str:
        """Convenience: return just the answer string; raise if blocked
        or routed to human review."""
        r = self.complete(prompt, task=task, output_tokens=output_tokens, model=model)
        if r.status == "blocked":
            raise BudgetExceeded(r.reason)
        if r.status == "needs_human_review":
            raise NeedsHumanReview(r.reason)
        if r.response is None:
            raise NeedsHumanReview("pipeline returned no response")
        return r.response

    def stats(self) -> dict:
        return self._pipe.stats()


def save_tokens(**config):
    """Decorator form of TokenSaver. Wraps your model-calling function.

    The wrapper mirrors your function's own call shape: the second positional
    argument is the model (my_llm(prompt, model, max_tokens)), and task /
    output_tokens stay keyword arguments, as before.
    """

    def deco(fn):
        saver = TokenSaver(fn, **config)

        @wraps(fn)
        def wrapper(prompt, model=None, task=None, output_tokens=None):
            return saver(prompt, model=model, task=task, output_tokens=output_tokens)

        wrapper.saver = saver  # access .saver.stats()
        return wrapper

    return deco
