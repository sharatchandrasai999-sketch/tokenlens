# Architecture

TokenLens is a cost-control toolkit: count tokens, price a request
across 16 models, trim/route/cap it, guard it against a budget, cache
it semantically, and call the model only on a miss. This document
describes the system as it stands after Phase 3 (core engine wired):
the pipeline returns typed `PipelineResult`s, drives the state
machine, routes by complexity, and verifies before it trusts.

## Request flow

```
                         +------------------+
                         |  CLI / API / lib |
                         +--------+---------+
                                  |
                     RequestStateMachine (RECEIVED)
                                  |
                    +-------------v--------------+
                    | optimize: trim / route / cap|  OPTIMIZING
                    +-------------+--------------+
                                  |
                    +-------------v--------------+
                    | guard: OK / WARN / BLOCK    |  GUARDING
                    +-------------+--------------+
                          |                 |
                    BLOCK |                 | OK / WARN
                          v                 v
                  BLOCKED -> CLOSED   +-----+------+
                                      | cache lookup|  CACHED -> CLOSED (hit)
                                      +-----+------+
                                            | miss
                                      +-----v------+
                                      | call model |  CALLING
                                      +-----+------+
                                            |
                                      +-----v------+
                                      | record spend| RECORDED -> CLOSED
                                      +------------+

Any state -> NEEDS_HUMAN_REVIEW when verification fails or a cache
similarity lands in the ambiguous band. Review is a terminal state
for the request: no response is returned, the spend is not recorded,
and the caller (`TokenSaver`) raises `NeedsHumanReview` so the human
in the loop cannot miss it.

Verification gates (Phase 3), in order:
  1. Cache-band check on every cache lookup: a similarity in
     [0.87, 0.92) routes to review whether it would have been a hit
     or a miss. Serving a possibly-wrong answer is the failure; the
     review decision is "does this cached answer apply to this
     prompt".
  2. Post-call cost verification: after the model call, the cost is
     recomputed from the real token counts and compared with the
     recorded cost. A mismatch routes to review and the spend is not
     recorded. In practice this is a regression tripwire: the numbers
     are computed twice, independently, so it fires on pricing or
     counting bugs, not on normal requests.
  3. Ledger re-sum: after recording, the ledger total is re-summed
     against (previous total + this cost). A mismatch routes to
     review.

The live pipeline's checks are deliberately narrower than the log
verifier's: a live request has no recorded cost to distrust, so
cost-math and token-count checks are tripwires, while the log path
(`tokenlens verify`, the benchmark) runs them against recorded data
where they do real work. The same engine serves both.
```

## Modules

| Module | Role |
| --- | --- |
| `tokenizer.py` | Token counting: tiktoken exact, pure-Python approx, `auto` fallback. |
| `pricing.py` | Load `prices.json`, cost math per 1M tokens. `cost_decimal` (Decimal, raises `UnknownModelError`) is the decision authority; `cost` is the float display helper delegating to it (ADR-001). |
| `optimizer.py` | `trim_prompt`, `route` (cheapest adequate model), `recommend_output_cap`, `fit_context`. |
| `linter.py` | Flag wasteful patterns before sending; high severity exits non-zero. |
| `budget.py` | `check_budget` (OK/WARN/BLOCK) and the JSON `SpendLedger`. |
| `cache.py` | `SemanticCache`: hashing embedder default, sentence-transformers pluggable, threshold eval with false-hit rate. TTL expiry added in Phase 3 (`ttl_seconds`). |
| `pipeline.py` | `Pipeline.complete`: optimize -> guard -> cache -> call -> verify -> record. Returns a typed `PipelineResult`, drives the state machine, records latency. Strict-typed since Phase 3. |
| `integrations.py` | `TokenSaver` / `@save_tokens`: drop the pipeline into your own code. Raises `BudgetExceeded` or `NeedsHumanReview` from the simple call form. |
| `analyzer.py` / `report.py` | Log analysis and terminal tables. Analyzer now parses via `ingestion`; unusable lines are skipped with reasons. |
| `app.py` | Streamlit dashboard. |
| `cli.py` | argparse CLI: count, optimize, lint, guard, analyze, complete, replay, models, verify *(new in Phase 3)*. |
| `config.py` *(new)* | pydantic-settings; every threshold in one place. |
| `errors.py` *(new)* | Typed errors, including `UnparseableRecordError` (Phase 3). |
| `telemetry.py` *(new)* | structlog JSON logging, p50/p95 latency tracking. |
| `models/schemas.py` *(new)* | Pydantic v2 boundary schemas; money is Decimal. `PipelineResult` now carries response, reason, complexity, latency, and verification. |
| `state_machine.py` *(new)* | Explicit request state machine + audit trail. |
| `verification/` *(new)* | Pure rules: cost-math, token-count, ledger-sum, cache-band checks. |
| `ingestion/` *(new, Phase 3)* | `parse_log_line` / `ingest_log`: messy log lines become records or are skipped with a reason. This is the extraction layer: TokenLens has no LLM extractor, because the input is already structured log text; the parser is the deterministic extractor. |
| `routing/` *(new, Phase 3)* | Complexity score (task, size, output at stake, cache ambiguity, count method) + tier router. Simple requests stay cheap; complex ones go to the most capable model. |
| `api/` *(new, Phase 5)* | FastAPI backend: complete, list, detail, review queue, review, metrics, Prometheus, and the single-file dashboard at `/dashboard`. |
| `store.py` *(new, Phase 5)* | SQLite persistence: one table, every pipeline result with its full payload and review state. |
| `api/dashboard.html` *(new, Phase 5)* | Single-file dashboard: metrics cards, run-a-request form, review queue with Approve/Deny, recent requests with detail. |

## Phase 5: the API, the store, and the review queue

`POST /v1/requests/complete` runs a prompt through the same
pipeline the CLI runs and persists the typed result to SQLite
(`store.py`, one table, stdlib only). `GET /v1/review-queue`
lists the requests awaiting a human; `POST
/v1/requests/{id}/review` decides one (ADR-010: approve executes
the recorded pending action — serve the cached answer, or record
the spend — deny closes the review without proceeding). A review
can be decided exactly once; a second decision is 409.
`GET /v1/metrics` and `GET /metrics` expose totals, cache rate,
latency, and pending reviews. The Streamlit dashboard gained a
"Live pipeline" tab that runs a prompt through `Pipeline` and
shows the typed result, including the review state.

## What this rebuild does not do yet

- The analyzer still prices unknown models at $0.00 for backwards
  compatibility; `tokenlens verify` is the tool that catches it.
- `check_budget` still takes floats; the pipeline converts from
  Decimal at the guard boundary (thresholds are 0.05/1.00, float-safe).
- The API's cache is per-process and in-memory; a restart starts
  cold. The store is the durable record, the cache is not.

## Known limitations (honest, by design)

- Prices in `prices.json` are examples and go stale; update them
  before trusting dollar figures.
- The approx estimator is ±15% vs exact BPE; tiktoken is the exact path.
- The hashing embedder catches near-identical prompts, not deep
  paraphrases; the threshold eval exists so the cutoff is measured.
