# Scripts

`generate_messy_data.py` lands in Phase 2: a deterministic generator
(seed 42) that produces 50+ messy request logs — missing fields, OCR
typos in model names, malformed JSONL lines, unknown models, stale
prices, contradictory ledger entries, and adversarial prompts — each
with ground-truth labels for the benchmark harness.
