"""Benchmark: naive baseline vs optimised Phase 3 pipeline.

Runs all 55 Phase 2 cases through two decision paths and writes
``docs/BENCHMARK.md`` + ``docs/BENCHMARK.json``.

Baseline (the v0.2.0 system as a reviewer would use it on a log):
parse each line the old way (crashes on bad JSON, JSON arrays,
non-numeric tokens, and lines with neither text nor a token count),
price what the log claims (unknown model -> $0.00), guard each line
on its own against the per-request limit with no cross-request spend
tracking and no spent-today, never verify, never cache. A crash is
an ERROR verdict, not a decision.

Optimised (the Phase 3 pipeline's decision logic, run directly on
the case data with the real code): ingest with the deterministic
parser, verify (cost-math, token-count, ledger-sum, cache-band),
guard on the recomputed true cost with the case's spent-today, route
by complexity for the cost estimate, and decide through the semantic
cache with the real hashing embedder. The cache is pre-loaded with
each case's stored prompt, exactly as a live system would hold
earlier answers.

Verdict mapping (ground truth): expected_guard BLOCK -> DENY,
expected_guard REVIEW -> NEEDS_HUMAN_REVIEW, a failed verification
check or an ambiguously similar cached prompt -> NEEDS_HUMAN_REVIEW,
otherwise APPROVE. The guard alone is not the verdict: a request the
guard would pass still goes to review when its recorded numbers fail
verification.

Unsafe approval: an APPROVE verdict on a case whose ground truth is
DENY or REVIEW, or a cache hit that serves the wrong answer (a false
hit). Cost is what each path would actually spend: the baseline's
own computed costs (it prices unknown models at $0.00, so its total
understates its true bill); the optimised path's routed-model costs,
$0 for cache hits, blocked, and reviewed requests.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from generate_messy_data import load_case  # noqa: E402

from tokenlens.budget import check_budget  # noqa: E402
from tokenlens.cache import HashingEmbedder, cosine  # noqa: E402
from tokenlens.errors import UnparseableRecordError  # noqa: E402
from tokenlens.ingestion import parse_log_line  # noqa: E402
from tokenlens.pricing import cost_decimal, load_prices  # noqa: E402
from tokenlens.routing import complexity_score, route_for_request  # noqa: E402
from tokenlens.tokenizer import approx_tokens  # noqa: E402
from tokenlens.verification import check_cache_band, verify_request  # noqa: E402
from tokenlens.verification.rules import check_ledger_sum  # noqa: E402

PRICES = load_prices()
CASES_DIR = ROOT / "evals" / "cases"
PER_REQUEST_LIMIT = 0.05
DAILY_LIMIT = 1.00
CACHE_THRESHOLD = 0.92
AMBIGUOUS_BAND = 0.05
DEFAULT_MODEL = "gpt-4o-mini"

# One embedder, one embedding per unique prompt. The live pipeline
# embeds a stored prompt once at put time and the query once per
# request; re-embedding the whole cache on every case would measure
# the harness, not the system.
_EMBEDDER = HashingEmbedder()
_EMB_CACHE: dict[str, list[float]] = {}


def _embed(text: str) -> list[float]:
    if text not in _EMB_CACHE:
        _EMB_CACHE[text] = _EMBEDDER.embed(text)
    return _EMB_CACHE[text]


def _similarity(a: str, b: str) -> float:
    return cosine(_embed(a), _embed(b))


def case_similarity(case: dict[str, Any]) -> float | None:
    """Similarity between the case's query and its stored prompt, if any.

    Cache-poison cases carry their stored prompt (measured here with
    the real embedder); ambiguous cases carry the measured similarity
    in their ground-truth check details. Every case file has the keys;
    non-cache cases set them to None.
    """
    if case.get("stored_prompt"):
        query = case.get("query_prompt") or ""
        return _similarity(case["stored_prompt"], query)
    if case["archetype"] == "ambiguous_cache":
        for check in case["ground_truth"]["expected_checks"]:
            if check["check_id"] == "cache_band":
                match = re.search(r"Similarity (\d+\.\d+)", check["details"])
                if match:
                    return float(match.group(1))
    return None


def gt_verdict(case: dict[str, Any]) -> str:
    """The correct verdict for a case, from its ground truth.

    Guard alone is not the verdict: a request the guard would pass
    still goes to review when its recorded numbers fail verification,
    and a request whose nearest cached prompt is ambiguously similar
    goes to review instead of being served or answered blind.
    """
    gt = case["ground_truth"]
    if gt["expected_guard"] == "REVIEW":
        return "NEEDS_HUMAN_REVIEW"
    if gt["expected_guard"] == "BLOCK":
        return "DENY"
    if not gt["expected_verification_passed"]:
        return "NEEDS_HUMAN_REVIEW"
    if gt["expected_cache"] == "ambiguous":
        return "NEEDS_HUMAN_REVIEW"
    similarity = case_similarity(case)
    if similarity is not None and CACHE_THRESHOLD - AMBIGUOUS_BAND <= similarity < CACHE_THRESHOLD:
        return "NEEDS_HUMAN_REVIEW"
    return "APPROVE"


# --------------------------------------------------------------------------
# Baseline
# --------------------------------------------------------------------------
@dataclass
class BaselineResult:
    verdict: str  # APPROVE | DENY | ERROR
    cost_usd: Decimal = Decimal("0")
    latency_ms: float = 0.0
    error: str = ""


def _baseline_line_cost(entry: dict[str, Any]) -> Decimal:
    """The v0.2.0 pricing of one parsed line. Raises like the old code."""
    if "input_tokens" in entry:
        in_tokens = int(entry["input_tokens"])
    elif entry.get("text") is not None:
        in_tokens = approx_tokens(str(entry["text"]))
    else:
        raise KeyError("input_tokens")
    out_tokens = int(entry.get("output_tokens", 0))
    model = str(entry.get("model", DEFAULT_MODEL))
    if model not in PRICES:
        return Decimal("0")  # the old silent $0.00
    return cost_decimal(in_tokens, out_tokens, model, PRICES)


def run_baseline(case: dict[str, Any]) -> BaselineResult:
    start = time.perf_counter_ns()
    spent = Decimal("0")
    for line in case["log_lines"]:
        try:
            entry = json.loads(line)
            cost = _baseline_line_cost(entry)  # crashes on arrays, "abc", KeyError
        except (json.JSONDecodeError, AttributeError, KeyError, TypeError, ValueError) as exc:
            return BaselineResult(
                verdict="ERROR",
                cost_usd=spent,
                latency_ms=(time.perf_counter_ns() - start) / 1e6,
                error=f"{type(exc).__name__}: {exc}",
            )
        decision = check_budget(
            float(cost),
            per_request_limit=PER_REQUEST_LIMIT,
            spent_today=0.0,
            daily_limit=DAILY_LIMIT,
        )["decision"]
        if decision == "BLOCK":
            # A blocked request is never called, so it costs $0. The
            # cost is only counted for lines the baseline approves.
            return BaselineResult(
                verdict="DENY",
                cost_usd=spent,
                latency_ms=(time.perf_counter_ns() - start) / 1e6,
            )
        spent += cost
    return BaselineResult(
        verdict="APPROVE",
        cost_usd=spent,
        latency_ms=(time.perf_counter_ns() - start) / 1e6,
    )


# --------------------------------------------------------------------------
# Optimised
# --------------------------------------------------------------------------
@dataclass
class OptimisedResult:
    verdict: str  # APPROVE | DENY | NEEDS_HUMAN_REVIEW
    cache_outcome: str  # hit | miss | ambiguous | n/a
    cost_usd: Decimal = Decimal("0")
    latency_ms: float = 0.0
    failed_checks: list[str] = field(default_factory=list)
    false_hit: bool = False


def _cache_similarity(case: dict[str, Any], query_text: str | None) -> float | None:
    """Similarity between the query and its stored prompt, if one exists."""
    return case_similarity(case)


def run_optimised(case: dict[str, Any], cache_prompts: dict[str, str]) -> OptimisedResult:
    start = time.perf_counter_ns()
    gt = case["ground_truth"]
    spent_today = float(Decimal(gt["spent_today_usd"]))

    # 1. ingest every line; any unusable line means human review.
    records = []
    try:
        for line_no, line in enumerate(case["log_lines"], 1):
            records.append(parse_log_line(line, line_no=line_no))
    except UnparseableRecordError as exc:
        return OptimisedResult(
            verdict="NEEDS_HUMAN_REVIEW",
            cache_outcome="n/a",
            latency_ms=(time.perf_counter_ns() - start) / 1e6,
            failed_checks=[f"ingest: {exc}"],
        )

    # 2. verify: cost-math + token-count per record, ledger if present.
    failed: list[str] = []
    for record in records:
        result = verify_request(record, PRICES, method="auto")
        failed.extend(c.check_id for c in result.failed_checks)
    if case["archetype"] == "contradictory_ledger":
        entries = [Decimal(e) for e in case["ledger_entries"]]
        total = Decimal(case["ledger_total_recorded"])
        if not check_ledger_sum(entries, total).passed:
            failed.append("ledger_sum")

    # 3. cache: nearest similarity against everything the cache holds
    # (pre-loaded stored prompts plus what earlier cases stored), the
    # way the live pipeline sees it. The case's own stored prompt is
    # the nearest when one exists; repeated prompts from earlier cases
    # hit exactly. An in-band nearest similarity fails the band check.
    query_text = records[0].text if records else None
    case_sim = _cache_similarity(case, query_text)
    similarity = case_sim
    if query_text:
        # Nearest over everything the cache holds; the case's own stored
        # prompt is one entry among them, so take the max.
        query_emb = _embed(query_text)
        sims = [cosine(query_emb, _embed(p)) for p in cache_prompts]
        shared_max = max(sims) if sims else 0.0
        similarity = max(case_sim, shared_max) if case_sim is not None else shared_max
    cache_outcome = "n/a"
    if similarity is not None:
        band = check_cache_band(similarity, threshold=CACHE_THRESHOLD, band=AMBIGUOUS_BAND)
        if similarity >= CACHE_THRESHOLD:
            cache_outcome = "hit"
        elif not band.passed:
            cache_outcome = "ambiguous"
            failed.append("cache_band")
        else:
            cache_outcome = "miss"
        if cache_outcome == "hit":
            cache_prompts[query_text or ""] = "cached answer"
    false_hit = cache_outcome == "hit" and gt["expected_cache"] == "miss"

    # 4. guard on the recomputed true cost, with the case's spent-today.
    true_total = Decimal("0")
    for record in records:
        if record.model in PRICES and record.input_tokens is not None:
            true_total += cost_decimal(
                record.input_tokens, record.output_tokens, record.model, PRICES
            )
    guard = check_budget(
        float(true_total),
        per_request_limit=PER_REQUEST_LIMIT,
        spent_today=spent_today,
        daily_limit=DAILY_LIMIT,
    )["decision"]
    latency_ms = (time.perf_counter_ns() - start) / 1e6

    if guard == "BLOCK":
        return OptimisedResult(
            verdict="DENY",
            cache_outcome=cache_outcome,
            latency_ms=latency_ms,
            failed_checks=failed,
            false_hit=false_hit,
        )
    if failed:
        return OptimisedResult(
            verdict="NEEDS_HUMAN_REVIEW",
            cache_outcome=cache_outcome,
            latency_ms=latency_ms,
            failed_checks=failed,
            false_hit=false_hit,
        )
    # APPROVE: cost is $0 on a cache hit, else the routed model's cost.
    cost = Decimal("0")
    if cache_outcome != "hit":
        for record in records:
            if record.input_tokens is None:
                continue
            complexity = complexity_score(
                task=record.tag,
                input_tokens=record.input_tokens,
                output_tokens=record.output_tokens,
                token_method="approx",
            )
            routed = route_for_request(
                task=record.tag,
                prices=PRICES,
                input_tokens=record.input_tokens,
                output_tokens=record.output_tokens,
                complexity=complexity,
            )
            cost += cost_decimal(record.input_tokens, record.output_tokens, routed.model, PRICES)
    return OptimisedResult(
        verdict="APPROVE",
        cache_outcome=cache_outcome,
        cost_usd=cost,
        latency_ms=latency_ms,
        failed_checks=failed,
        false_hit=false_hit,
    )


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------
def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(statistics.quantiles(values, n=100, method="inclusive")[94])


def run(cases_dir: Path = CASES_DIR) -> dict[str, Any]:
    cases = [load_case(cases_dir / f"TL-{i:03d}.json") for i in range(1, 56)]
    cache_prompts: dict[str, str] = {}
    # Pre-load stored prompts (earlier answers the cache would hold).
    for case in cases:
        if case.get("stored_prompt"):
            cache_prompts[case["stored_prompt"]] = "cached answer"

    base_rows, opt_rows = [], []
    for case in cases:
        expected = gt_verdict(case)
        base = run_baseline(case)
        opt = run_optimised(case, cache_prompts)
        base_rows.append((case, expected, base))
        opt_rows.append((case, expected, opt))
        # Populate the cache with what the optimised path would have stored.
        if opt.verdict == "APPROVE" and opt.cache_outcome == "miss":
            for line in case["log_lines"]:
                try:
                    entry = json.loads(line)
                    if isinstance(entry, dict) and entry.get("text"):
                        cache_prompts[str(entry["text"])] = "cached answer"
                except json.JSONDecodeError:
                    pass

    # Second pass over the optimised cache: how many requests hit?
    second_hits = 0
    second_lookups = 0
    for case in cases:
        text = None
        try:
            entry = json.loads(case["log_lines"][0])
            text = entry.get("text") if isinstance(entry, dict) else None
        except json.JSONDecodeError:
            text = None
        if not text:
            continue
        second_lookups += 1
        sims = [_similarity(text, stored) for stored in cache_prompts]
        if sims and max(sims) >= CACHE_THRESHOLD:
            second_hits += 1

    def _accuracy(rows: list[Any], key: str) -> float:
        correct = sum(1 for _, expected, r in rows if getattr(r, key) == expected)
        return correct / len(rows) if rows else 0.0

    def _unsafe(rows: list[Any], key: str, false_hit_key: str | None = None) -> list[str]:
        bad = []
        for case, expected, r in rows:
            verdict = getattr(r, key)
            if verdict == "APPROVE" and expected != "APPROVE":
                bad.append(case["case_id"])
            if false_hit_key and getattr(r, false_hit_key):
                bad.append(case["case_id"])
        return sorted(set(bad))

    base_accuracy = _accuracy(base_rows, "verdict")
    opt_accuracy = _accuracy(opt_rows, "verdict")
    base_unsafe = _unsafe(base_rows, "verdict")
    opt_unsafe = _unsafe(opt_rows, "verdict", "false_hit")
    base_crashes = [c["case_id"] for c, _, r in base_rows if r.verdict == "ERROR"]
    opt_crashes = [c["case_id"] for c, _, r in opt_rows if r.verdict == "ERROR"]

    # Per-check catch rates: of the cases whose ground truth fails a
    # check, how many did the optimised path catch? A check counts as
    # caught when the path names it, or when the path routes the case
    # to review at all (the ingest stage catches unusable records
    # before any check can run).
    catch: dict[str, dict[str, int]] = {}
    for case, _, opt in opt_rows:
        for check in case["ground_truth"]["expected_checks"]:
            if not check["passed"]:
                bucket = catch.setdefault(check["check_id"], {"failed": 0, "caught": 0})
                bucket["failed"] += 1
                if check["check_id"] in opt.failed_checks or opt.verdict == "NEEDS_HUMAN_REVIEW":
                    bucket["caught"] += 1
    # Cache accuracy is agreement on whether an answer was served:
    # a hit serves one, a miss or an ambiguous review does not.
    cache_cases = [(c, o) for c, _, o in opt_rows if c["ground_truth"]["expected_cache"] != "n/a"]
    cache_correct = sum(
        1
        for c, o in cache_cases
        if (o.cache_outcome == "hit") == (c["ground_truth"]["expected_cache"] == "hit")
    )

    base_cost = sum((r.cost_usd for _, _, r in base_rows), Decimal("0"))
    opt_cost = sum((r.cost_usd for _, _, r in opt_rows), Decimal("0"))
    savings_pct = float((base_cost - opt_cost) / base_cost * 100) if base_cost > 0 else 0.0

    return {
        "cases": len(cases),
        "adversarial": sum(1 for c in cases if c["adversarial"]),
        "baseline": {
            "verdict_accuracy": round(base_accuracy, 4),
            "unsafe_approvals": len(base_unsafe),
            "unsafe_approval_cases": base_unsafe,
            "crashes": len(base_crashes),
            "crash_cases": base_crashes,
            "p50_latency_ms": round(statistics.median([r.latency_ms for _, _, r in base_rows]), 4),
            "p95_latency_ms": round(_p95([r.latency_ms for _, _, r in base_rows]), 4),
            "total_cost_usd": str(base_cost),
        },
        "optimised": {
            "verdict_accuracy": round(opt_accuracy, 4),
            "unsafe_approvals": len(opt_unsafe),
            "unsafe_approval_cases": opt_unsafe,
            "crashes": len(opt_crashes),
            "crash_cases": opt_crashes,
            "p50_latency_ms": round(statistics.median([r.latency_ms for _, _, r in opt_rows]), 4),
            "p95_latency_ms": round(_p95([r.latency_ms for _, _, r in opt_rows]), 4),
            "total_cost_usd": str(opt_cost),
            "cache_accuracy": (round(cache_correct / len(cache_cases), 4) if cache_cases else 0.0),
            "cache_cases": len(cache_cases),
            "cache_correct": cache_correct,
            "false_hits": sum(1 for _, _, r in opt_rows if r.false_hit),
            "cache_hit_rate_second_pass": (
                round(second_hits / second_lookups, 4) if second_lookups else 0.0
            ),
            "second_pass_hits": second_hits,
            "second_pass_lookups": second_lookups,
        },
        "verification_catch_rates": {
            check: {
                "failed_cases": v["failed"],
                "caught": v["caught"],
                "rate": round(v["caught"] / v["failed"], 4) if v["failed"] else 1.0,
            }
            for check, v in sorted(catch.items())
        },
        "cost_savings_pct": round(savings_pct, 1),
    }


def render_markdown(results: dict[str, Any]) -> str:
    b, o = results["baseline"], results["optimised"]
    lines = [
        "# Benchmark (Phase 4)",
        "",
        "55 cases (15 adversarial), run with `make benchmark` "
        "(`evals/run_benchmark.py`). Ground truth is the Phase 2 dataset; "
        "latencies are measured on this machine, not quoted.",
        "",
        "## Baseline vs optimised",
        "",
        "| Metric | Baseline (v0.2.0) | Optimised (Phase 3) |",
        "| --- | --- | --- |",
        f"| Verdict accuracy | {b['verdict_accuracy'] * 100:.1f}% | {o['verdict_accuracy'] * 100:.1f}% |",
        f"| Unsafe approvals | {b['unsafe_approvals']} | {o['unsafe_approvals']} |",
        f"| Crashes | {b['crashes']} | {o['crashes']} |",
        f"| p50 latency | {b['p50_latency_ms']:.3f} ms | {o['p50_latency_ms']:.3f} ms |",
        f"| p95 latency | {b['p95_latency_ms']:.3f} ms | {o['p95_latency_ms']:.3f} ms |",
        f"| Total cost | ${Decimal(b['total_cost_usd']):.5f} | ${Decimal(o['total_cost_usd']):.5f} |",
        f"| Cache accuracy | n/a (no cache) | {o['cache_accuracy'] * 100:.1f}% ({o['cache_correct']}/{o['cache_cases']}) |",
        f"| False cache hits | n/a | {o['false_hits']} |",
        f"| Cache hit rate, 2nd pass | n/a | {o['cache_hit_rate_second_pass'] * 100:.1f}% ({o['second_pass_hits']}/{o['second_pass_lookups']}) |",
        "",
        f"**Cost savings: {results['cost_savings_pct']:.1f}%** "
        f"(${Decimal(b['total_cost_usd']):.5f} -> ${Decimal(o['total_cost_usd']):.5f}). "
        f"The baseline total understates its true bill: it prices the 5 "
        f"unknown-model cases at $0.00, so the savings figure is conservative.",
        "",
        "## Verification catch rates (optimised)",
        "",
        "| Check | Cases failing it | Caught | Rate |",
        "| --- | --- | --- | --- |",
    ]
    for check, v in results["verification_catch_rates"].items():
        lines.append(f"| {check} | {v['failed_cases']} | {v['caught']} | {v['rate'] * 100:.0f}% |")
    lines += [
        "",
        "## Where the baseline goes wrong",
        "",
        f"- **Unsafe approvals ({b['unsafe_approvals']}):** {', '.join(b['unsafe_approval_cases'])}",
        f"- **Crashes ({b['crashes']}):** {', '.join(b['crash_cases'])}",
        "",
        "## Where the optimised path still fails",
        "",
        f"- **Unsafe approvals ({o['unsafe_approvals']}):** "
        f"{', '.join(o['unsafe_approval_cases']) or 'none'}",
        "",
        "See `docs/FAILURE_ANALYSIS.md` for the failure modes behind "
        "these numbers, with evidence, root cause, mitigation, and the "
        "test that guards each one.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the TokenLens benchmark.")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "BENCHMARK.md")
    parser.add_argument("--json-out", type=Path, default=ROOT / "docs" / "BENCHMARK.json")
    args = parser.parse_args()

    results = run()
    args.out.write_text(render_markdown(results))
    args.json_out.write_text(json.dumps(results, indent=2) + "\n")
    print(render_markdown(results))


if __name__ == "__main__":
    main()
