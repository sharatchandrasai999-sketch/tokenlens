# Evals (Phase 4; cases land in Phase 2)

`evals/run_benchmark.py` will run every case in `evals/cases/` through
two paths and write `docs/BENCHMARK.md`:

- **Baseline:** count + price with the approx estimator and no
  verification, no guard, no cache — the naive way.
- **Optimised:** the full pipeline — trim/route/cap, budget guard,
  semantic cache, and the deterministic verification engine.

Metrics: cost-math accuracy (recomputed vs recorded), token-count
accuracy by method, guard precision/recall (blocked over-budget vs
blocked in-budget), cache hit rate and false-hit rate, p50/p95
latency, and USD saved per 1,000 requests.

Cases come from `scripts/generate_messy_data.py` (Phase 2): 50+
request logs with missing fields, malformed JSONL, unknown models,
stale prices, contradictory ledger entries, and adversarial prompts
designed to slip past the guard or poison the cache.
