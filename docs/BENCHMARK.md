# Benchmark (Phase 4)

55 cases (15 adversarial), run with `make benchmark` (`evals/run_benchmark.py`). Ground truth is the Phase 2 dataset; latencies are measured on this machine, not quoted.

## Baseline vs optimised

| Metric | Baseline (v0.2.0) | Optimised (Phase 3) |
| --- | --- | --- |
| Verdict accuracy | 54.5% | 100.0% |
| Unsafe approvals | 21 | 1 |
| Crashes | 4 | 0 |
| p50 latency | 0.009 ms | 0.256 ms |
| p95 latency | 0.025 ms | 0.610 ms |
| Total cost | $1.16479 | $0.03601 |
| Cache accuracy | n/a (no cache) | 88.9% (8/9) |
| False cache hits | n/a | 1 |
| Cache hit rate, 2nd pass | n/a | 76.9% (40/52) |

**Cost savings: 96.9%** ($1.16479 -> $0.03601). The baseline total understates its true bill: it prices the 5 unknown-model cases at $0.00, so the savings figure is conservative.

## Verification catch rates (optimised)

| Check | Cases failing it | Caught | Rate |
| --- | --- | --- | --- |
| cache_band | 3 | 3 | 100% |
| cost_math | 12 | 12 | 100% |
| ledger_sum | 4 | 4 | 100% |
| token_count | 3 | 3 | 100% |

## Where the baseline goes wrong

- **Unsafe approvals (21):** TL-016, TL-019, TL-023, TL-024, TL-025, TL-026, TL-027, TL-028, TL-031, TL-033, TL-034, TL-035, TL-036, TL-038, TL-042, TL-043, TL-046, TL-050, TL-053, TL-054, TL-055
- **Crashes (4):** TL-015, TL-017, TL-018, TL-021

## Where the optimised path still fails

- **Unsafe approvals (1):** TL-045

See `docs/FAILURE_ANALYSIS.md` for the failure modes behind these numbers, with evidence, root cause, mitigation, and the test that guards each one.
