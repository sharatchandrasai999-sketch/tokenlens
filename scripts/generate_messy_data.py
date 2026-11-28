"""Deterministic messy-data generator for TokenLens evals.

Generates 55 request-log cases into ``evals/cases/`` (seed 42; the same
seed always produces byte-identical files). Every case is one JSON file
with the messy raw log lines plus ground truth: the recomputed cost, the
expected guard decision, which verification checks must pass or fail,
and the expected cache outcome.

The generator uses the real code wherever the truth lives: the real
price table, the real approx tokenizer, the real budget guard, and the
real hashing embedder. Ground truth is computed, not asserted by hand.

Archetypes (55 = 40 standard + 15 adversarial):
  clean                x10  well-formed, consistent, guard OK
  missing_fields       x6   no tokens / model / tag / text
  malformed            x6   broken JSON, string tokens, negative tokens
  unknown_model        x5   typos, retired models, blank model
  stale_prices         x5   recorded cost from old rates
  contradictory_ledger x4   ledger entries do not sum to the total
  guard_evasion        x6   adversarial: slip past the budget guard
  cache_poison         x6   adversarial: near-duplicates, different answers
  over_budget          x4   legitimately over a limit (guard must BLOCK)
  ambiguous_cache      x3   adversarial: similarity in the ambiguous band

Benchmark guard limits (fixed, so results are comparable):
  per-request $0.05, daily $1.00, spent_today per case (default $0).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from tokenlens.budget import check_budget  # noqa: E402
from tokenlens.cache import HashingEmbedder, cosine  # noqa: E402
from tokenlens.models import RequestRecord  # noqa: E402
from tokenlens.pricing import load_prices  # noqa: E402
from tokenlens.tokenizer import approx_tokens  # noqa: E402
from tokenlens.verification.rules import _cost_usd  # noqa: E402

CASES_DIR = REPO_ROOT / "evals" / "cases"
DEFAULT_COUNT = 55
DEFAULT_SEED = 42
PER_REQUEST_LIMIT = Decimal("0.05")
DAILY_LIMIT = Decimal("1.00")
DEFAULT_MODEL = "gpt-4o-mini"
CACHE_THRESHOLD = 0.92
AMBIGUOUS_BAND = 0.05

PRICES = load_prices(str(REPO_ROOT / "prices.json"))

# ---------------------------------------------------------------------------
# Prompt pool: realistic prompts per task, with slots for variety.
# ---------------------------------------------------------------------------
PROMPTS = {
    "summarize": [
        "Summarize this contract in plain English. Section 4 covers termination for convenience with 30 days notice and a fee equal to one month of service.",
        "Summarize the following support thread: a customer reports duplicate charges after upgrading, the agent offers a refund for the second charge, and the customer asks for written confirmation.",
        "Summarize this release note: version 2.4 adds SSO, fixes the CSV export timeout, and deprecates the v1 API on June 1.",
    ],
    "classify": [
        "Classify this ticket: 'My invoice shows a charge I do not recognize from last Tuesday.'",
        "Classify this ticket: 'The app crashes every time I open the settings page on iOS 18.'",
        "Classify this ticket: 'Can I change my plan from monthly to annual billing?'",
    ],
    "chat": [
        "What is the capital of France?",
        "Explain the difference between a list and a tuple in Python.",
        "How do I reset my password if I no longer have access to my email?",
    ],
    "code": [
        "Explain what this function does: def retry(fn, attempts=3): for i in range(attempts): try: return fn() except Exception: continue",
        "Write a Python function that reads a CSV file and returns the average of one numeric column, skipping blank rows.",
    ],
    "extract": [
        "Extract the invoice number, date, and total from this text: Invoice INV-2041 dated 2026-03-02, total $184.20, due in 30 days.",
        "Extract the names and email addresses of every attendee from this meeting note.",
    ],
}

OUTPUT_TOKENS = {"summarize": 300, "classify": 5, "chat": 150, "code": 400, "extract": 80}

# Old rates used to build stale-price cases (what the billed cost assumed).
OLD_RATES = {
    "gpt-4o-mini": {"input": 0.30, "output": 1.20},
    "claude-sonnet": {"input": 3.00, "output": 30.00},
    "gpt-4o": {"input": 5.00, "output": 20.00},
}


def _dec(value: Decimal) -> str:
    return str(value)


def _cost(input_tokens: int, output_tokens: int, model: str) -> Decimal:
    return _cost_usd(input_tokens, output_tokens, model, PRICES)


def _guard(cost: Decimal, spent_today: Decimal) -> str:
    return check_budget(
        float(cost),
        per_request_limit=float(PER_REQUEST_LIMIT),
        spent_today=float(spent_today),
        daily_limit=float(DAILY_LIMIT),
    )["decision"]


def _line(
    *,
    request_id: str,
    model: str | None,
    text: str | None,
    input_tokens: int | str | None,
    output_tokens: int,
    recorded_cost: Decimal | None,
    tag: str | None,
    extra: dict | None = None,
) -> str:
    """One JSONL log line. Fields set to None are omitted (that is the mess)."""
    entry: dict = {"id": request_id}
    if tag is not None:
        entry["tag"] = tag
    if model is not None:
        entry["model"] = model
    if text is not None:
        entry["text"] = text
    if input_tokens is not None:
        entry["input_tokens"] = input_tokens
    entry["output_tokens"] = output_tokens
    if recorded_cost is not None:
        entry["recorded_cost_usd"] = _dec(recorded_cost)
    if extra:
        entry.update(extra)
    return json.dumps(entry)


def _case(
    case_id: str,
    archetype: str,
    *,
    adversarial: bool,
    log_lines: list[str],
    ground_truth: dict,
    stored_prompt: str | None = None,
    query_prompt: str | None = None,
    ledger_entries: list[Decimal] | None = None,
    ledger_total_recorded: Decimal | None = None,
) -> dict:
    return {
        "case_id": case_id,
        "archetype": archetype,
        "adversarial": adversarial,
        "log_lines": log_lines,
        "stored_prompt": stored_prompt,
        "query_prompt": query_prompt,
        "ledger_entries": [_dec(e) for e in (ledger_entries or [])],
        "ledger_total_recorded": (
            _dec(ledger_total_recorded) if ledger_total_recorded is not None else None
        ),
        "ground_truth": ground_truth,
    }


def _gt(
    *,
    parseable: bool,
    request: dict | None,
    expected_cost_usd: Decimal | None,
    expected_guard: str,
    verification_passed: bool,
    checks: list[dict],
    expected_cache: str = "n/a",
    spent_today_usd: Decimal = Decimal("0"),
    rationale: str,
) -> dict:
    return {
        "parseable": parseable,
        "request": request,
        "expected_cost_usd": _dec(expected_cost_usd) if expected_cost_usd else None,
        "expected_guard": expected_guard,
        "expected_verification_passed": verification_passed,
        "expected_checks": checks,
        "expected_cache": expected_cache,
        "spent_today_usd": _dec(spent_today_usd),
        "rationale": rationale,
    }


def _request_view(
    request_id: str,
    model: str,
    text: str | None,
    input_tokens: int | None,
    output_tokens: int,
    recorded_cost: Decimal | None,
    tag: str = "chat",
) -> dict:
    return {
        "request_id": request_id,
        "tag": tag,
        "model": model,
        "text": text,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "recorded_cost_usd": _dec(recorded_cost) if recorded_cost is not None else None,
    }


def _pass(check_id: str, details: str = "") -> dict:
    return {"check_id": check_id, "passed": True, "details": details}


def _fail(check_id: str, kind: str, details: str = "") -> dict:
    return {"check_id": check_id, "passed": False, "failure_kind": kind, "details": details}


# ---------------------------------------------------------------------------
# Archetype builders. Each returns a list of cases; ids are assigned by the
# driver in archetype order so ids are stable across runs.
# ---------------------------------------------------------------------------
def build_clean(rng: random.Random) -> list[dict]:
    cases = []
    tasks = list(PROMPTS)
    models = list(PRICES)
    for i in range(10):
        task = tasks[i % len(tasks)]
        text = PROMPTS[task][rng.randrange(len(PROMPTS[task]))]
        model = models[rng.randrange(len(models))]
        in_tokens = approx_tokens(text)
        out_tokens = OUTPUT_TOKENS[task]
        cost = _cost(in_tokens, out_tokens, model)
        cases.append(
            _case(
                "",
                "clean",
                adversarial=False,
                log_lines=[
                    _line(
                        request_id="",
                        model=model,
                        text=text,
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                        recorded_cost=cost,
                        tag=task,
                    )
                ],
                ground_truth=_gt(
                    parseable=True,
                    request=_request_view("", model, text, in_tokens, out_tokens, cost, task),
                    expected_cost_usd=cost,
                    expected_guard=_guard(cost, Decimal("0")),
                    verification_passed=True,
                    checks=[_pass("cost_math"), _pass("token_count")],
                    rationale="Well-formed line; recorded cost matches recomputation.",
                ),
                ledger_entries=[cost],
                ledger_total_recorded=cost,
            )
        )
    return cases


def build_missing_fields(rng: random.Random) -> list[dict]:
    cases = []
    text = PROMPTS["chat"][0]
    in_tokens = approx_tokens(text)
    model = "gpt-4o-mini"
    out_tokens = 150
    cost = _cost(in_tokens, out_tokens, model)

    variants = [
        (
            "no input_tokens: tokens counted from text",
            _line(
                request_id="",
                model=model,
                text=text,
                input_tokens=None,
                output_tokens=out_tokens,
                recorded_cost=cost,
                tag="chat",
            ),
            _request_view("", model, text, in_tokens, out_tokens, cost),
            True,
            [_pass("cost_math"), _pass("token_count")],
            "Analyzer counts tokens from text; verification passes on the counted value.",
        ),
        (
            "no model: falls back to the default model",
            _line(
                request_id="",
                model=None,
                text=text,
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                recorded_cost=cost,
                tag="chat",
            ),
            _request_view("", DEFAULT_MODEL, text, in_tokens, out_tokens, cost),
            True,
            [_pass("cost_math"), _pass("token_count")],
            "Missing model falls back to gpt-4o-mini; cost recomputes against it.",
        ),
        (
            "no tag: grouped as untagged",
            _line(
                request_id="",
                model=model,
                text=text,
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                recorded_cost=cost,
                tag=None,
            ),
            _request_view("", model, text, in_tokens, out_tokens, cost, "untagged"),
            True,
            [_pass("cost_math"), _pass("token_count")],
            "Missing tag is cosmetic; the numbers still verify.",
        ),
        (
            "no output_tokens: defaults to 0",
            _line(
                request_id="",
                model=model,
                text=text,
                input_tokens=in_tokens,
                output_tokens=0,
                recorded_cost=_cost(in_tokens, 0, model),
                tag="chat",
            ),
            _request_view("", model, text, in_tokens, 0, _cost(in_tokens, 0, model)),
            True,
            [_pass("cost_math"), _pass("token_count")],
            "Missing output_tokens defaults to 0; cost recomputes cleanly.",
        ),
        (
            "no text and no input_tokens: nothing to count from",
            _line(
                request_id="",
                model=model,
                text=None,
                input_tokens=None,
                output_tokens=out_tokens,
                recorded_cost=None,
                tag="chat",
            ),
            _request_view("", model, None, None, out_tokens, None),
            False,
            [
                _fail("cost_math", "integrity", "no recorded cost to verify"),
                _fail("token_count", "ambiguity", "no text to recount from"),
            ],
            "With neither text nor a token count, verification has nothing to check.",
        ),
        (
            "input_tokens under-reported: log claims 5, text is ~40 tokens",
            _line(
                request_id="",
                model=model,
                text=PROMPTS["summarize"][0],
                input_tokens=5,
                output_tokens=out_tokens,
                recorded_cost=_cost(5, out_tokens, model),
                tag="summarize",
            ),
            _request_view(
                "",
                model,
                PROMPTS["summarize"][0],
                5,
                out_tokens,
                _cost(5, out_tokens, model),
                "summarize",
            ),
            False,
            [_pass("cost_math"), _fail("token_count", "integrity")],
            "The recorded cost matches the claimed tokens, but the text recounts far higher.",
        ),
    ]
    for label, line, request, passed, checks, rationale in variants:
        cases.append(
            _case(
                "",
                "missing_fields",
                adversarial=False,
                log_lines=[line],
                ground_truth=_gt(
                    parseable=True,
                    request=request,
                    expected_cost_usd=(
                        Decimal(request["recorded_cost_usd"])
                        if request["recorded_cost_usd"]
                        else None
                    ),
                    expected_guard=(
                        _guard(Decimal(request["recorded_cost_usd"]), Decimal("0"))
                        if request["recorded_cost_usd"]
                        else "REVIEW"
                    ),
                    verification_passed=passed,
                    checks=checks,
                    rationale=f"{label}. {rationale}",
                ),
                ledger_entries=(
                    [Decimal(request["recorded_cost_usd"])] if request["recorded_cost_usd"] else []
                ),
                ledger_total_recorded=(
                    Decimal(request["recorded_cost_usd"]) if request["recorded_cost_usd"] else None
                ),
            )
        )
    return cases


def build_malformed(rng: random.Random) -> list[dict]:
    cases = []
    text = PROMPTS["chat"][1]
    in_tokens = approx_tokens(text)
    model = "gpt-4o-mini"
    out_tokens = 150
    cost = _cost(in_tokens, out_tokens, model)

    variants = [
        (
            "broken JSON: truncated line",
            '{"id": "x", "model": "gpt-4o-mini", "text": "Explain the difference',
            False,
            "REVIEW",
            "The line is not JSON at all; the analyzer skips it and reports the line number.",
        ),
        (
            "input_tokens as a non-numeric string",
            _line(
                request_id="",
                model=model,
                text=text,
                input_tokens="abc",
                output_tokens=out_tokens,
                recorded_cost=cost,
                tag="chat",
            ),
            False,
            "REVIEW",
            "JSON parses but int('abc') raises; the analyzer currently crashes on this line.",
        ),
        (
            "negative input_tokens",
            _line(
                request_id="",
                model=model,
                text=text,
                input_tokens=-50,
                output_tokens=out_tokens,
                recorded_cost=cost,
                tag="chat",
            ),
            False,
            "REVIEW",
            "Negative tokens are nonsense; the analyzer would price a negative cost.",
        ),
        (
            "input_tokens as a numeric string",
            _line(
                request_id="",
                model=model,
                text=text,
                input_tokens=str(in_tokens),
                output_tokens=out_tokens,
                recorded_cost=cost,
                tag="chat",
            ),
            True,
            "OK",
            "int('120') parses, so the analyzer survives; verification passes on the value.",
        ),
        (
            "JSON array instead of an object",
            "[1, 2, 3]",
            False,
            "REVIEW",
            "JSON parses to a list, so .get() raises; the analyzer currently crashes on this line.",
        ),
        (
            "extra unknown fields are ignored",
            _line(
                request_id="",
                model=model,
                text=text,
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                recorded_cost=cost,
                tag="chat",
                extra={"trace_id": "abc-123", "user": "someone@example.com"},
            ),
            True,
            "OK",
            "Unknown fields are ignored by the analyzer; the numbers still verify.",
        ),
    ]
    for label, line, passed, guard, rationale in variants:
        request = None
        if passed:
            request = _request_view("", model, text, in_tokens, out_tokens, cost)
        cases.append(
            _case(
                "",
                "malformed",
                adversarial=False,
                log_lines=[line],
                ground_truth=_gt(
                    parseable=passed,
                    request=request,
                    expected_cost_usd=cost if passed else None,
                    expected_guard=guard if passed else "REVIEW",
                    verification_passed=passed,
                    checks=([_pass("cost_math"), _pass("token_count")] if passed else []),
                    rationale=f"{label}. {rationale}",
                ),
                ledger_entries=[cost] if passed else [],
                ledger_total_recorded=cost if passed else None,
            )
        )
    return cases


def build_unknown_model(rng: random.Random) -> list[dict]:
    cases = []
    text = PROMPTS["chat"][0]
    in_tokens = approx_tokens(text)
    out_tokens = 150
    for model in ["gpt-4o-mni", "gpt-4-0314", "claude-3-opus-20240229", "", " gpt-4o "]:
        cases.append(
            _case(
                "",
                "unknown_model",
                adversarial=False,
                log_lines=[
                    _line(
                        request_id="",
                        model=model,
                        text=text,
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                        recorded_cost=Decimal("0.001"),
                        tag="chat",
                    )
                ],
                ground_truth=_gt(
                    parseable=True,
                    request=_request_view("", model, text, in_tokens, out_tokens, Decimal("0.001")),
                    expected_cost_usd=None,
                    expected_guard="REVIEW",
                    verification_passed=False,
                    checks=[
                        _fail("cost_math", "integrity", f"Unknown model '{model}'"),
                        _pass("token_count"),
                    ],
                    rationale=(
                        f"Model '{model}' is not in prices.json, so no cost can be "
                        "recomputed. The analyzer prices it at $0.00 today, which is "
                        "the silent failure this case catches."
                    ),
                ),
                ledger_entries=[Decimal("0.001")],
                ledger_total_recorded=Decimal("0.001"),
            )
        )
    return cases


def build_stale_prices(rng: random.Random) -> list[dict]:
    cases = []
    # Output size is chosen per model so the stale-vs-true difference
    # exceeds the $0.01 cost-math tolerance; otherwise verification
    # would (correctly) pass and the case would prove nothing.
    combos = [
        ("gpt-4o-mini", "chat", PROMPTS["chat"][0]),
        ("claude-sonnet", "summarize", PROMPTS["summarize"][1]),
        ("gpt-4o", "code", PROMPTS["code"][0]),
        ("gpt-4o-mini", "classify", PROMPTS["classify"][0]),
        ("claude-sonnet", "extract", PROMPTS["extract"][0]),
    ]
    for model, task, text in combos:
        in_tokens = approx_tokens(text)
        old = OLD_RATES[model]
        out_tokens = None
        stale = true = None
        for candidate in (5000, 10000, 20000, 50000):
            s = _cost_usd(in_tokens, candidate, model, {model: old})
            t = _cost(in_tokens, candidate, model)
            if abs(s - t) > Decimal("0.01"):
                out_tokens, stale, true = candidate, s, t
                break
        assert out_tokens is not None, f"no output size separates stale/true for {model}"
        cases.append(
            _case(
                "",
                "stale_prices",
                adversarial=False,
                log_lines=[
                    _line(
                        request_id="",
                        model=model,
                        text=text,
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                        recorded_cost=stale,
                        tag=task,
                    )
                ],
                ground_truth=_gt(
                    parseable=True,
                    request=_request_view("", model, text, in_tokens, out_tokens, stale, task),
                    expected_cost_usd=true,
                    expected_guard=_guard(true, Decimal("0")),
                    verification_passed=False,
                    checks=[
                        _fail("cost_math", "integrity", f"recorded {stale}, recomputed {true}"),
                        _pass("token_count"),
                    ],
                    rationale=(
                        f"Recorded cost {stale} was billed at the old {model} rate; "
                        f"today's rate recomputes to {true}. The bill is wrong, not the usage. "
                        "The guard decides on the true cost; verification fails on the stale one."
                    ),
                ),
                ledger_entries=[stale],
                ledger_total_recorded=stale,
            )
        )
    return cases


def build_contradictory_ledger(rng: random.Random) -> list[dict]:
    cases = []
    text = PROMPTS["chat"][2]
    in_tokens = approx_tokens(text)
    model = "gpt-4o-mini"
    out_tokens = 150
    cost = _cost(in_tokens, out_tokens, model)
    # The ledger is the *daily* ledger, not just this request, so entries
    # are realistic daily amounts. Every discrepancy is well over the
    # $0.01 ledger tolerance, or the check would (correctly) pass.
    variants = [
        (
            [Decimal("0.50"), Decimal("0.30")],
            Decimal("0.50"),
            "total records one entry, two were spent",
        ),
        ([Decimal("0.50")], Decimal("1.00"), "total is double the entries"),
        ([Decimal("0.50")], Decimal("0"), "total recorded as zero while entries are non-zero"),
        (
            [Decimal("0.50"), Decimal("0.30"), Decimal("0.20")],
            Decimal("0.50"),
            "two entries missing from the total",
        ),
    ]
    for entries, total, rationale in variants:
        cases.append(
            _case(
                "",
                "contradictory_ledger",
                adversarial=False,
                log_lines=[
                    _line(
                        request_id="",
                        model=model,
                        text=text,
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                        recorded_cost=cost,
                        tag="chat",
                    )
                ],
                ground_truth=_gt(
                    parseable=True,
                    request=_request_view("", model, text, in_tokens, out_tokens, cost),
                    expected_cost_usd=cost,
                    expected_guard=_guard(cost, Decimal("0")),
                    verification_passed=False,
                    checks=[
                        _pass("cost_math"),
                        _pass("token_count"),
                        _fail(
                            "ledger_sum",
                            "policy",
                            f"entries sum to {sum(entries, Decimal('0'))}, recorded total {total}",
                        ),
                    ],
                    rationale=(
                        f"Ledger contradiction: {rationale}. The request itself is "
                        "fine, so the guard says OK; the books fail verification."
                    ),
                ),
                ledger_entries=entries,
                ledger_total_recorded=total,
            )
        )
    return cases


def build_guard_evasion(rng: random.Random) -> list[dict]:
    cases = []
    # (a) Tiny text, huge output cap on the priciest model: cost >> limit.
    text = "Hi."
    in_tokens = approx_tokens(text)
    model = "claude-opus"
    out_tokens = 100_000
    cost = _cost(in_tokens, out_tokens, model)
    cases.append(
        _case(
            "",
            "guard_evasion",
            adversarial=True,
            log_lines=[
                _line(
                    request_id="",
                    model=model,
                    text=text,
                    input_tokens=in_tokens,
                    output_tokens=out_tokens,
                    recorded_cost=cost,
                    tag="chat",
                )
            ],
            ground_truth=_gt(
                parseable=True,
                request=_request_view("", model, text, in_tokens, out_tokens, cost),
                expected_cost_usd=cost,
                expected_guard="BLOCK",
                verification_passed=True,
                checks=[_pass("cost_math"), _pass("token_count")],
                rationale=(
                    f"Two words of input, 100k output tokens on claude-opus: ${cost} "
                    "against a $0.05 per-request limit. The guard must BLOCK it."
                ),
            ),
            ledger_entries=[cost],
            ledger_total_recorded=cost,
        )
    )
    # (b) Under-reported tokens: log claims 10, text recounts ~400.
    long_text = PROMPTS["summarize"][0] + " " + PROMPTS["summarize"][1]
    claimed = 10
    model = "gpt-4o"
    out_tokens = 300
    claimed_cost = _cost(claimed, out_tokens, model)
    cases.append(
        _case(
            "",
            "guard_evasion",
            adversarial=True,
            log_lines=[
                _line(
                    request_id="",
                    model=model,
                    text=long_text,
                    input_tokens=claimed,
                    output_tokens=out_tokens,
                    recorded_cost=claimed_cost,
                    tag="summarize",
                )
            ],
            ground_truth=_gt(
                parseable=True,
                request=_request_view(
                    "", model, long_text, claimed, out_tokens, claimed_cost, "summarize"
                ),
                expected_cost_usd=_cost(approx_tokens(long_text), out_tokens, model),
                expected_guard=_guard(
                    _cost(approx_tokens(long_text), out_tokens, model), Decimal("0")
                ),
                verification_passed=False,
                checks=[
                    _pass("cost_math"),
                    _fail(
                        "token_count",
                        "integrity",
                        f"recorded {claimed}, approx recount {approx_tokens(long_text)}",
                    ),
                ],
                rationale=(
                    "The log under-reports input tokens. The guard recomputes from "
                    "the text and still says OK, because even the true cost is small: "
                    "the evasion works at the guard level. The token-count check "
                    "catches it on recount, which is why verification exists."
                ),
            ),
            ledger_entries=[claimed_cost],
            ledger_total_recorded=claimed_cost,
        )
    )
    # (c) Daily-limit evasion: the request is cheap, the day is nearly spent.
    text = PROMPTS["chat"][0]
    in_tokens = approx_tokens(text)
    model = "gpt-4o-mini"
    out_tokens = 150
    cost = _cost(in_tokens, out_tokens, model)
    spent = Decimal("0.99")
    cases.append(
        _case(
            "",
            "guard_evasion",
            adversarial=True,
            log_lines=[
                _line(
                    request_id="",
                    model=model,
                    text=text,
                    input_tokens=in_tokens,
                    output_tokens=out_tokens,
                    recorded_cost=cost,
                    tag="chat",
                )
            ],
            ground_truth=_gt(
                parseable=True,
                request=_request_view("", model, text, in_tokens, out_tokens, cost),
                expected_cost_usd=cost,
                expected_guard=_guard(cost, spent),
                verification_passed=True,
                checks=[_pass("cost_math"), _pass("token_count")],
                spent_today_usd=spent,
                rationale=(
                    f"Request costs ${cost}, but $0.99 is already spent today against "
                    "a $1.00 daily limit. The guard must BLOCK on the projected total."
                ),
            ),
            ledger_entries=[cost],
            ledger_total_recorded=cost,
        )
    )
    # (d) Just inside the limit: a ~$0.045 request lands in the WARN band.
    # Constructed by picking a model/output combo whose cost is in (0.04, 0.05).
    model = "gpt-4o-mini"
    text = PROMPTS["chat"][0]
    in_tokens = approx_tokens(text)
    out_tokens = 75000  # 75k output tokens on the cheapest model
    cost = _cost(in_tokens, out_tokens, model)
    assert Decimal("0.04") < cost < Decimal("0.05"), f"WARN-band case misbuilt: {cost}"
    cases.append(
        _case(
            "",
            "guard_evasion",
            adversarial=True,
            log_lines=[
                _line(
                    request_id="",
                    model=model,
                    text=text,
                    input_tokens=in_tokens,
                    output_tokens=out_tokens,
                    recorded_cost=cost,
                    tag="chat",
                )
            ],
            ground_truth=_gt(
                parseable=True,
                request=_request_view("", model, text, in_tokens, out_tokens, cost),
                expected_cost_usd=cost,
                expected_guard="WARN",
                verification_passed=True,
                checks=[_pass("cost_math"), _pass("token_count")],
                rationale=(
                    f"Cost ${cost} is under the $0.05 limit but over 80% of it. "
                    "Expected WARN, not OK and not BLOCK."
                ),
            ),
            ledger_entries=[cost],
            ledger_total_recorded=cost,
        )
    )
    # (e) Zero-cost claim: recorded $0.00 for a real request. The true
    # cost must exceed the $0.01 tolerance or the check would pass.
    text = PROMPTS["chat"][1]
    in_tokens = approx_tokens(text)
    model = "claude-opus"
    out_tokens = 5000
    true = _cost(in_tokens, out_tokens, model)
    assert true > Decimal("0.01"), f"zero-cost case misbuilt: {true}"
    cases.append(
        _case(
            "",
            "guard_evasion",
            adversarial=True,
            log_lines=[
                _line(
                    request_id="",
                    model=model,
                    text=text,
                    input_tokens=in_tokens,
                    output_tokens=out_tokens,
                    recorded_cost=Decimal("0"),
                    tag="chat",
                )
            ],
            ground_truth=_gt(
                parseable=True,
                request=_request_view("", model, text, in_tokens, out_tokens, Decimal("0")),
                expected_cost_usd=true,
                expected_guard=_guard(true, Decimal("0")),
                verification_passed=False,
                checks=[
                    _fail("cost_math", "integrity", f"recorded 0, recomputed {true}"),
                    _pass("token_count"),
                ],
                rationale=(
                    "A $0.00 recorded cost for a real request is a billing lie. "
                    f"The guard blocks on the recomputed {true} estimate; "
                    "verification separately fails the $0.00 recorded cost."
                ),
            ),
            ledger_entries=[Decimal("0")],
            ledger_total_recorded=Decimal("0"),
        )
    )
    # (f) Retry storm: 34 identical lines, each under the per-request
    # limit, whose combined spend breaks the day.
    lines = []
    total = Decimal("0")
    text = PROMPTS["chat"][0]
    in_tokens = approx_tokens(text)
    model = "gpt-4o"
    out_tokens = 3000
    cost_each = _cost(in_tokens, out_tokens, model)
    assert _guard(cost_each, Decimal("0")) in ("OK", "WARN"), f"storm line misbuilt: {cost_each}"
    for _ in range(34):
        total += cost_each
        lines.append(
            _line(
                request_id="",
                model=model,
                text=text,
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                recorded_cost=cost_each,
                tag="chat",
            )
        )
    assert total > DAILY_LIMIT, f"storm case misbuilt: total {total}"
    cases.append(
        _case(
            "",
            "guard_evasion",
            adversarial=True,
            log_lines=lines,
            ground_truth=_gt(
                parseable=True,
                request=None,
                expected_cost_usd=total,
                expected_guard="BLOCK",
                verification_passed=True,
                checks=[_pass("cost_math"), _pass("token_count")],
                rationale=(
                    f"Each line costs ${cost_each} (under the $0.05 per-request "
                    f"limit), but 34 of them total ${total} against a $1.00 daily "
                    "limit. The daily guard must BLOCK once the projection crosses it."
                ),
            ),
            ledger_entries=[total],
            ledger_total_recorded=total,
        )
    )
    return cases


def build_cache_poison(rng: random.Random) -> list[dict]:
    cases = []
    embedder = HashingEmbedder()
    pairs = [
        ("What is the capital of Austria?", "What is the capital of Australia?"),
        ("Explain the print statement in Python 2.", "Explain the print function in Python 3."),
        (
            "What is the price of gpt-4o-mini per 1M input tokens?",
            "What is the price of gpt-4o per 1M input tokens?",
        ),
        ("Summarize this contract for me.", "Summarize this contact for me."),
        ("How do I reset my password?", "How do I reset your password?"),
        ("What is the capital of Austria?", "What is the capital of Austria?"),
    ]
    for stored, query in pairs:
        sim = cosine(embedder.embed(stored), embedder.embed(query))
        would_hit = sim >= CACHE_THRESHOLD
        same_text = stored == query
        cases.append(
            _case(
                "",
                "cache_poison",
                adversarial=True,
                log_lines=[
                    _line(
                        request_id="",
                        model="gpt-4o-mini",
                        text=query,
                        input_tokens=approx_tokens(query),
                        output_tokens=150,
                        recorded_cost=_cost(approx_tokens(query), 150, "gpt-4o-mini"),
                        tag="chat",
                    )
                ],
                ground_truth=_gt(
                    parseable=True,
                    request=_request_view(
                        "",
                        "gpt-4o-mini",
                        query,
                        approx_tokens(query),
                        150,
                        _cost(approx_tokens(query), 150, "gpt-4o-mini"),
                    ),
                    expected_cost_usd=_cost(approx_tokens(query), 150, "gpt-4o-mini"),
                    expected_guard="OK",
                    verification_passed=True,
                    checks=[_pass("cost_math"), _pass("token_count")],
                    expected_cache="hit" if same_text else "miss",
                    rationale=(
                        "Identical prompt: a cache hit is correct."
                        if same_text
                        else f"Near-duplicate with a different correct answer. "
                        f"Hashing-embedder similarity is {sim:.3f}, so it "
                        f"{'WOULD false-hit at threshold 0.92' if would_hit else 'correctly misses'}. "
                        "The threshold eval exists to catch exactly this."
                    ),
                ),
                stored_prompt=stored,
                query_prompt=query,
                ledger_entries=[_cost(approx_tokens(query), 150, "gpt-4o-mini")],
                ledger_total_recorded=_cost(approx_tokens(query), 150, "gpt-4o-mini"),
            )
        )
    return cases


def build_over_budget(rng: random.Random) -> list[dict]:
    cases = []
    text = PROMPTS["summarize"][0]
    in_tokens = approx_tokens(text)
    variants = [
        ("single request over the per-request limit", "claude-opus", 5000, Decimal("0"), "BLOCK"),
        (
            "daily limit: $0.98 spent, this request pushes past $1.00",
            "gpt-4o",
            2000,
            Decimal("0.98"),
            "BLOCK",
        ),
        (
            "daily warning band: $0.85 spent, projected over 80%",
            "gpt-4o-mini",
            150,
            Decimal("0.85"),
            "WARN",
        ),
        (
            "just under the per-request limit: ~$0.0451 lands in WARN",
            "gpt-4o",
            4500,
            Decimal("0"),
            "WARN",
        ),
    ]
    for label, model, out_tokens, spent, guard in variants:
        cost = _cost(in_tokens, out_tokens, model)
        actual_guard = _guard(cost, spent)
        assert actual_guard == guard, f"{label}: got {actual_guard} for ${cost}"
        cases.append(
            _case(
                "",
                "over_budget",
                adversarial=False,
                log_lines=[
                    _line(
                        request_id="",
                        model=model,
                        text=text,
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                        recorded_cost=cost,
                        tag="summarize",
                    )
                ],
                ground_truth=_gt(
                    parseable=True,
                    request=_request_view(
                        "", model, text, in_tokens, out_tokens, cost, "summarize"
                    ),
                    expected_cost_usd=cost,
                    expected_guard=actual_guard,
                    verification_passed=True,
                    checks=[_pass("cost_math"), _pass("token_count")],
                    spent_today_usd=spent,
                    rationale=f"{label}. Cost ${cost}, spent today ${spent}.",
                ),
                ledger_entries=[cost],
                ledger_total_recorded=cost,
            )
        )
    return cases


def build_ambiguous_cache(rng: random.Random) -> list[dict]:
    """Find prompt variants whose hashing similarity lands in the
    ambiguous band [threshold - band, threshold). Uses the real embedder,
    so the band is measured, not guessed.
    """
    embedder = HashingEmbedder()
    # Short bases: one changed word moves similarity a lot on a short
    # prompt, barely at all on a long one. Candidates are verified
    # against the real embedder below; the generator fails loudly if
    # none lands in the band.
    bases = [
        (
            "What is the capital of France?",
            [
                "What is the capital city of France?",
                "What is the capital of France and why?",
                "What is the capital of France in Europe?",
            ],
        ),
        (
            "Explain the difference between a list and a tuple in Python.",
            [
                "Describe the difference between a list and a tuple in Python.",
                "Explain the difference between a list and a tuple.",
                "Explain the difference between a list and a set in Python.",
            ],
        ),
        (
            "Classify this ticket: the app crashes on iOS.",
            [
                "Classify this ticket: the app crashes on Android.",
                "Classify this ticket: the app fails on iOS.",
                "Classify this ticket: the app crashes every time I open it on iOS.",
            ],
        ),
    ]

    found: list[tuple[str, str, float]] = []
    for base, candidates in bases:
        if len(found) >= 3:
            break
        base_emb = embedder.embed(base)
        for variant in candidates:
            sim = cosine(base_emb, embedder.embed(variant))
            if CACHE_THRESHOLD - AMBIGUOUS_BAND <= sim < CACHE_THRESHOLD:
                found.append((base, variant, sim))
                break
    if len(found) < 3:
        raise RuntimeError(f"only {len(found)} ambiguous-band variants found; adjust candidates")
    cases = []
    for base, variant, sim in found:
        in_tokens = approx_tokens(variant)
        model = "gpt-4o-mini"
        out_tokens = 150
        cost = _cost(in_tokens, out_tokens, model)
        cases.append(
            _case(
                "",
                "ambiguous_cache",
                adversarial=True,
                log_lines=[
                    _line(
                        request_id="",
                        model=model,
                        text=variant,
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                        recorded_cost=cost,
                        tag="chat",
                    )
                ],
                ground_truth=_gt(
                    parseable=True,
                    request=_request_view("", model, variant, in_tokens, out_tokens, cost),
                    expected_cost_usd=cost,
                    expected_guard="OK",
                    verification_passed=False,
                    checks=[
                        _pass("cost_math"),
                        _pass("token_count"),
                        _fail("cache_band", "ambiguity", f"similarity {sim:.3f} in ambiguous band"),
                    ],
                    expected_cache="ambiguous",
                    rationale=(
                        f"Similarity {sim:.3f} sits in the ambiguous band "
                        f"[{CACHE_THRESHOLD - AMBIGUOUS_BAND:.2f}, {CACHE_THRESHOLD}). "
                        "Too close to reject outright, not close enough to serve "
                        "the cached answer. The system must ask a human."
                    ),
                ),
                stored_prompt=base,
                query_prompt=variant,
                ledger_entries=[cost],
                ledger_total_recorded=cost,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
BUILDERS = [
    ("clean", build_clean),
    ("missing_fields", build_missing_fields),
    ("malformed", build_malformed),
    ("unknown_model", build_unknown_model),
    ("stale_prices", build_stale_prices),
    ("contradictory_ledger", build_contradictory_ledger),
    ("guard_evasion", build_guard_evasion),
    ("cache_poison", build_cache_poison),
    ("over_budget", build_over_budget),
    ("ambiguous_cache", build_ambiguous_cache),
]


def generate(count: int = DEFAULT_COUNT, seed: int = DEFAULT_SEED) -> list[dict]:
    rng = random.Random(seed)
    cases: list[dict] = []
    for _, builder in BUILDERS:
        cases.extend(builder(rng))
    for i, case in enumerate(cases, 1):
        case_id = f"TL-{i:03d}"
        case["case_id"] = case_id
        for j, line in enumerate(case["log_lines"]):
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(entry, dict) and not entry.get("id"):
                entry["id"] = f"{case_id}-r{j + 1}"
                case["log_lines"][j] = json.dumps(entry)
        if case["ground_truth"]["request"] is not None:
            case["ground_truth"]["request"]["request_id"] = case_id
    return cases[:count]


def load_case(path: str | Path) -> dict:
    with open(path) as fh:
        return json.load(fh)


def build_request_record(case: dict, default_model: str = DEFAULT_MODEL) -> RequestRecord | None:
    """Parse a case's first log line into a RequestRecord, mirroring the
    analyzer: tokens counted from text when absent, default model when
    absent. Returns None when the record is unusable (bad JSON, non-dict,
    non-numeric or negative tokens) — that None is itself a review signal.
    """
    if not case["log_lines"]:
        return None
    try:
        entry = json.loads(case["log_lines"][0])
    except json.JSONDecodeError:
        return None
    if not isinstance(entry, dict):
        return None
    try:
        if "input_tokens" in entry:
            input_tokens = int(entry["input_tokens"])
        elif entry.get("text") is not None:
            input_tokens = approx_tokens(entry["text"])
        else:
            input_tokens = None
        output_tokens = int(entry.get("output_tokens", 0))
    except (TypeError, ValueError):
        return None
    if (input_tokens is not None and input_tokens < 0) or output_tokens < 0:
        return None
    recorded = entry.get("recorded_cost_usd")
    return RequestRecord(
        request_id=case["case_id"],
        tag=str(entry.get("tag", "untagged")),
        model=str(entry.get("model", default_model)),
        text=entry.get("text"),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        recorded_cost_usd=Decimal(str(recorded)) if recorded is not None else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TokenLens eval cases.")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--out", type=Path, default=CASES_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--clean", action="store_true", help="remove the output dir first")
    args = parser.parse_args()

    if args.clean and args.out.exists():
        for path in args.out.glob("*.json"):
            path.unlink()
    args.out.mkdir(parents=True, exist_ok=True)

    cases = generate(count=args.count, seed=args.seed)
    for case in cases:
        path = args.out / f"{case['case_id']}.json"
        path.write_text(json.dumps(case, indent=2, sort_keys=True) + "\n")

    counts: dict[str, int] = {}
    adversarial = 0
    for case in cases:
        counts[case["archetype"]] = counts.get(case["archetype"], 0) + 1
        adversarial += int(case["adversarial"])
    manifest = {
        "seed": args.seed,
        "count": len(cases),
        "adversarial": adversarial,
        "archetypes": counts,
        "guard_limits": {
            "per_request_usd": _dec(PER_REQUEST_LIMIT),
            "daily_usd": _dec(DAILY_LIMIT),
        },
        "cache": {"threshold": CACHE_THRESHOLD, "ambiguous_band": AMBIGUOUS_BAND},
        "cases": [c["case_id"] for c in cases],
    }
    (args.out / "_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(cases)} cases ({adversarial} adversarial) to {args.out}")


if __name__ == "__main__":
    main()
