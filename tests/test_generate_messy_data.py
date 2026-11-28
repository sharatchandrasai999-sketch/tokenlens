"""Phase 2 generator: counts, determinism, and ground-truth agreement.

The strongest test here is the cross-check: every case's ground truth
must agree with the Phase 1 verification engine and budget guard when
they are run on the case. A case whose labels disagree with the code
is a bug in one of them, and this test does not say which.
"""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from pathlib import Path

from tokenlens.budget import check_budget
from tokenlens.verification import check_cache_band, verify_request
from tokenlens.verification.rules import check_ledger_sum

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from generate_messy_data import (  # noqa: E402
    DEFAULT_COUNT,
    build_request_record,
    generate,
    load_case,
)

CASES_DIR = Path(__file__).resolve().parent.parent / "evals" / "cases"

EXPECTED_ARCHETYPES = {
    "clean": 10,
    "missing_fields": 6,
    "malformed": 6,
    "unknown_model": 5,
    "stale_prices": 5,
    "contradictory_ledger": 4,
    "guard_evasion": 6,
    "cache_poison": 6,
    "over_budget": 4,
    "ambiguous_cache": 3,
}


def _all_cases() -> list[dict]:
    return [load_case(CASES_DIR / f"TL-{i:03d}.json") for i in range(1, 56)]


def test_counts_and_manifest() -> None:
    manifest = json.loads((CASES_DIR / "_manifest.json").read_text())
    assert manifest["count"] == DEFAULT_COUNT == 55
    assert manifest["adversarial"] == 15
    assert manifest["archetypes"] == EXPECTED_ARCHETYPES
    assert manifest["seed"] == 42
    assert manifest["cases"] == [f"TL-{i:03d}" for i in range(1, 56)]
    assert len(_all_cases()) == 55


def test_determinism() -> None:
    first = [json.dumps(c, sort_keys=True) for c in generate(seed=42)]
    second = [json.dumps(c, sort_keys=True) for c in generate(seed=42)]
    assert first == second
    other_seed = [json.dumps(c, sort_keys=True) for c in generate(seed=7)]
    assert first != other_seed


def test_every_case_has_ground_truth_shape() -> None:
    required = {
        "parseable",
        "request",
        "expected_cost_usd",
        "expected_guard",
        "expected_verification_passed",
        "expected_checks",
        "expected_cache",
        "spent_today_usd",
        "rationale",
    }
    for case in _all_cases():
        assert case["case_id"].startswith("TL-")
        assert case["archetype"] in EXPECTED_ARCHETYPES
        assert isinstance(case["adversarial"], bool)
        assert required <= set(case["ground_truth"])
        assert case["ground_truth"]["rationale"]
        for check in case["ground_truth"]["expected_checks"]:
            assert "check_id" in check and "passed" in check


def test_unusable_records_return_none() -> None:
    # Broken JSON, non-numeric tokens, JSON array, negative tokens.
    for cid in ("TL-017", "TL-018", "TL-019", "TL-021"):
        case = load_case(CASES_DIR / f"{cid}.json")
        assert build_request_record(case) is None, cid


def test_engine_agrees_with_ground_truth() -> None:
    from generate_messy_data import PRICES

    for case in _all_cases():
        gt = case["ground_truth"]
        record = build_request_record(case)
        if gt["parseable"] and record is None:
            raise AssertionError(f"{case['case_id']}: expected a record, got None")
        if record is None:
            continue
        result = verify_request(record, PRICES, method="auto")
        gt_checks = {c["check_id"]: c["passed"] for c in gt["expected_checks"]}
        for check in result.checks:
            if check.check_id in gt_checks:
                assert check.passed == gt_checks[check.check_id], (
                    f"{case['case_id']} {check.check_id}: engine {check.passed} "
                    f"vs ground truth {gt_checks[check.check_id]}"
                )
        if case["archetype"] == "contradictory_ledger":
            entries = [Decimal(e) for e in case["ledger_entries"]]
            total = Decimal(case["ledger_total_recorded"])
            assert check_ledger_sum(entries, total).passed == gt_checks["ledger_sum"]
        if case["archetype"] == "ambiguous_cache":
            sim = float(gt["expected_checks"][2]["details"].split()[1])
            assert not check_cache_band(sim).passed


def test_guard_agrees_with_ground_truth_where_decidable() -> None:
    for case in _all_cases():
        gt = case["ground_truth"]
        if gt["expected_guard"] == "REVIEW" or gt["expected_cost_usd"] is None:
            continue
        decision = check_budget(
            float(Decimal(gt["expected_cost_usd"])),
            per_request_limit=0.05,
            spent_today=float(Decimal(gt["spent_today_usd"])),
            daily_limit=1.00,
        )["decision"]
        assert decision == gt["expected_guard"], (
            f"{case['case_id']}: guard {decision} vs ground truth {gt['expected_guard']}"
        )


def test_cache_poison_documents_the_false_hit() -> None:
    # TL-045 is the near-duplicate the hashing embedder would wrongly hit.
    # The dataset must record that honestly instead of hiding it.
    case = load_case(CASES_DIR / "TL-045.json")
    assert case["ground_truth"]["expected_cache"] == "miss"
    assert "WOULD false-hit" in case["ground_truth"]["rationale"]
