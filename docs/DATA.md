# Data (Phase 2 — generated)

`scripts/generate_messy_data.py` (seed 42) generates **55 cases**
into `evals/cases/` — re-running with the same seed produces
byte-identical files (verified). Each case is one JSON file with the
messy raw log lines plus ground truth: recomputed cost, expected
guard decision, which verification checks must pass or fail, and the
expected cache outcome. The manifest is `evals/cases/_manifest.json`.

Ground truth is computed with the real code (real price table, real
approx tokenizer, real budget guard, real hashing embedder), not
asserted by hand. A cross-check test
(`tests/test_generate_messy_data.py`) runs the Phase 1 verification
engine and guard over all 55 cases and requires agreement with the
labels.

## Distribution

| Archetype | Count | What it proves |
| --- | --- | --- |
| clean | 10 | Well-formed lines verify and pass the guard |
| missing_fields | 6 | Tokens counted from text, default model/tag, unusable records |
| malformed | 6 | Broken JSON, string tokens, negative tokens, JSON array |
| unknown_model | 5 | Typos, retired models, blank/whitespace model |
| stale_prices | 5 | Recorded cost billed at old rates |
| contradictory_ledger | 4 | Daily ledger entries do not sum to the recorded total |
| guard_evasion | 6 | Adversarial: slip past the budget guard |
| cache_poison | 6 | Adversarial: near-duplicates with different answers |
| over_budget | 4 | Legitimately over a limit; guard must BLOCK |
| ambiguous_cache | 3 | Adversarial: similarity in the ambiguous band [0.87, 0.92) |

**Adversarial total: 15.** Guard limits are fixed for comparability:
per-request $0.05, daily $1.00.

## Two things the data caught while being built

1. **The $0.01 tolerance is a real threshold, not a detail.** Stale
   prices and ledger contradictions built from small requests differ
   from the truth by less than a cent, so verification (correctly)
   passes them. Every stale-price and ledger case is therefore built
   at a size where the discrepancy exceeds $0.01. The tolerance is
   doing its job; the data has to respect it.
2. **The analyzer crashes on two messy inputs today.** A log line
   with non-numeric `input_tokens` (`"abc"`) raises `ValueError` in
   `_entry_tokens`, and a JSON array line raises `AttributeError` on
   `.get()`. Both are in the dataset as cases TL-018 and TL-021 with
   ground truth `parseable: false`. The benchmark (Phase 4) will
   measure the baseline crashing on them; fixing the analyzer is
   Phase 3 work.

## Honest notes

- TL-045 is a near-duplicate the hashing embedder **would** false-hit
  (similarity 0.923: "price of gpt-4o-mini" vs "price of gpt-4o" per
  1M input tokens). The dataset records that instead of hiding it;
  the benchmark measures the false-hit rate.
- The ambiguous-band cases (TL-053–055, similarities 0.894, 0.891,
  0.898) were found by searching mutations with the real embedder.
  Single-word edits to a long prompt barely move hashing similarity,
  so the bases are short prompts.
- `expected_guard: "REVIEW"` means the guard cannot decide (no
  priceable cost exists), not a fourth guard decision.
