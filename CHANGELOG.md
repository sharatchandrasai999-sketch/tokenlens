# Changelog

## Unreleased (2026-11-28) — Phase 5: recruiter-ready UI & API

- `tokenlens serve` runs the FastAPI backend (dashboard at
  `http://127.0.0.1:8000/dashboard`): complete, list, detail,
  review queue, review, metrics, Prometheus.
- `store.py`: SQLite persistence (stdlib only, one table,
  `data/tokenlens.db`) — every pipeline result with its full
  payload and review state. Postgres is a one-file swap (ADR-009).
- Review semantics (ADR-010): approving a review executes the
  recorded pending action — serve the cached answer, or record the
  spend. Denying closes the review without proceeding. A review can
  be decided exactly once (second decision is 409).
- `PipelineResult` now carries `estimated_cost_usd` and
  `pending_action`; the pipeline shows the reviewer the candidate
  cached answer on ambiguous reviews and the response + cost on
  verification failures. `SemanticCache.nearest()` exposes the
  closest stored answer without the threshold.
- Streamlit dashboard gains a "Live pipeline" tab running the typed
  pipeline with its review state, verification, and audit trail.
- Live smoke test on a real server: complete → ambiguous → review
  queue → approve → cached, second approve 409, metrics and
  Prometheus verified.
- Test suite: 123 → 138 tests (15 new: store, API, review flow).

## Unreleased (2026-11-28) — Phase 4: automated benchmark & failure analysis

- `evals/run_benchmark.py` (`make benchmark`): runs all 55 cases
  through the v0.2.0 baseline and the Phase 3 optimised path and
  writes `docs/BENCHMARK.md` + `docs/BENCHMARK.json`.
- Measured: baseline 54.5% verdict accuracy, 21 unsafe approvals,
  4 crashes, $1.16479; optimised **100%** verdict accuracy, **1**
  unsafe approval (TL-045, the documented false cache hit), 0
  crashes, $0.03601 — **96.9% cost savings**. Verification catch
  rates 100% on all four checks; cache accuracy 8/9; second-pass
  cache hit rate 76.9%. Optimised p95 latency 0.718 ms vs baseline
  0.046 ms — verification costs about 0.3 ms per request.
- `docs/FAILURE_ANALYSIS.md`: five real failure modes with evidence,
  root cause, mitigation, and guarding test — stale prices, unknown
  model at $0.00, analyzer crashes, the TL-045 false cache hit, and
  the retry storm — plus the documented router-upcharge trade-off
  (TL-040: complexity routing takes a $0.045 request to $0.45).
- Test suite: 116 → 123 tests (7 new benchmark tests).

## Unreleased (2026-11-28) — Phase 3: core engine, cost router & verification

- `Pipeline.complete` now returns a typed `PipelineResult` (Decimal
  cost, response, reason, complexity, latency, verification, audit
  trail) and drives the request state machine on every request.
  `TokenSaver.complete` returns the same type; the simple call form
  raises `NeedsHumanReview` (new) when a request lands in review.
- Complexity router (`routing/`): a 0..1 score from task, input size,
  output at stake, cache ambiguity, and count method picks the tier —
  simple requests stay on the cheapest adequate model, complex ones
  go to the most capable. `optimizer.route` is kept as the cheap-tier
  primitive.
- Decimal cost authority: `pricing.cost_decimal` (raises
  `UnknownModelError` instead of a silent $0.00); `pricing.cost`
  delegates to it. Pipeline, guard estimate, and verification all use
  Decimal.
- Ingestion (`ingestion/`): `parse_log_line` / `ingest_log` turn
  messy JSONL into typed records or skip the line with a named reason
  (`UnparseableRecordError`). The analyzer, replay, and verify
  commands all use it — the Phase 2 crash cases (TL-018, TL-021) no
  longer crash anything.
- Verification gates live in the pipeline: ambiguous cache similarity
  routes to review (hit or miss); post-call cost is recomputed and a
  mismatch goes to review without recording the spend; the ledger
  total is re-summed after recording.
- `tokenlens verify <log>` runs the verification engine over a log
  and exits 1 on any failure or unusable line.
- Cache TTL (`SemanticCache(ttl_seconds=...)`); expired entries miss.
- `pipeline.py` is now fully strict-typed (removed from the mypy
  lenient list).
- Test suite: 89 → 116 tests (27 new: ingestion, routing, TTL,
  pipeline gates, CLI verify).

## Unreleased (2026-11-28) — Phase 2: messy data pipeline & ground truth

- `scripts/generate_messy_data.py` (seed 42, byte-identical re-runs):
  55 cases in `evals/cases/` — clean ×10, missing_fields ×6,
  malformed ×6, unknown_model ×5, stale_prices ×5,
  contradictory_ledger ×4, guard_evasion ×6, cache_poison ×6,
  over_budget ×4, ambiguous_cache ×3 (15 adversarial). Ground truth
  per case: recomputed cost, expected guard decision, expected
  verification checks, expected cache outcome.
- Ground truth is computed with the real code (price table, approx
  tokenizer, budget guard, hashing embedder), and a cross-check test
  requires the Phase 1 engine to agree with every label.
- Two real findings from building the data: the $0.01 cost-math
  tolerance means stale-price and ledger cases must be built large
  enough for the discrepancy to exceed a cent; and the analyzer
  currently crashes on non-numeric `input_tokens` and on JSON-array
  lines (cases TL-018, TL-021) — fixing that is Phase 3 work.
- TL-045 documents a real false-hit risk: the hashing embedder scores
  the gpt-4o-mini vs gpt-4o price question at 0.923, above the 0.92
  threshold, so it would serve the wrong answer.
- Test suite: 82 → 89 tests (7 new generator tests; 88 passing, 1
  skipped without the optional `tiktoken` install).

## Unreleased (2026-11-28) — Phase 1: architecture & scaffolding

Production-grade rebuild, Phase 1. The v0.2.0 CLI, pipeline, cache, and
dashboard are unchanged; everything below is additive.

- Typed Pydantic v2 schemas (`src/tokenlens/models/schemas.py`): request
  records, cost breakdowns, guard decisions, pipeline results,
  verification verdicts. Money is Decimal, never float.
- Explicit request state machine (`state_machine.py`): RECEIVED →
  OPTIMIZING → GUARDING → CACHED/CALLING → RECORDED → CLOSED, with
  BLOCKED and NEEDS_HUMAN_REVIEW as first-class states and an audit
  trail on every transition.
- Deterministic verification engine (`verification/`): pure rules that
  re-derive cost from tokens and prices, token counts from text, ledger
  totals from entries, and flag ambiguous cache similarities. Failures
  carry a kind (integrity / policy / ambiguity).
- Structured telemetry (`telemetry.py`): structlog JSON logging plus a
  p50/p95 latency tracker for the Phase 4 benchmark.
- Single settings source (`config.py`, pydantic-settings, `TOKENLENS_*`
  env vars) and typed errors (`errors.py`).
- FastAPI app factory (`api/`, `/health` only for now; routes in Phase 5),
  multi-stage `Dockerfile`, `docker-compose.yml`, `.env.example`.
- `docs/ARCHITECTURE.md`, `docs/DECISIONS.md` (ADRs 001–005), `docs/DATA.md`;
  `evals/` and `scripts/` placeholders for Phases 2 and 4.
- Tooling: ruff + mypy strict (new modules; legacy modules lenient until
  Phase 3), `make lint`, `make typecheck`, `make benchmark`, `make run`.
- Lint/format normalization: the whole repo now passes `ruff check` and
  `ruff format` (17 pre-existing style issues fixed in the old code —
  semicolons, ambiguous one-letter variables, `assert False` in a test —
  no behavior changed).
- Test suite: 56 → 82 tests (26 new: state machine, verification,
  schemas, telemetry, API health; the exact-tiktoken check skips
  without the optional `tiktoken` install).

## Unreleased (2026-11-01)

- SpendLedger no longer silently resets on a corrupt ledger file: it warns on stderr naming the path, preserves the file as `<path>.corrupt`, and starts fresh. A missing file is still just an empty ledger.
- `trim_prompt` now drops every repeated line, not just consecutive ones (first occurrence kept, order preserved).
- `tokenlens analyze` and `replay` skip malformed JSONL lines instead of crashing: they warn on stderr with the skipped line numbers, and `analyze` reports them in the result as `skipped_lines`.
- `@save_tokens` (and `TokenSaver.complete`) now accept a per-call model: `my_llm(prompt, "gpt-4o-mini", 500)` reaches your function as the model instead of binding to `task`. The keyword form is unchanged.

- Fixed pip installs: `prices.json` now ships inside the package, so `tokenlens count` works outside the checkout (previously it failed with a missing prices.json after a plain pip install).
- Added a trusted-publishing workflow (`.github/workflows/publish.yml`) for PyPI — no API token stored in the repo.

- Distribution renamed to `tokenlens-cli` on PyPI, because `tokenlens` is already taken there by an unrelated SDK (tokenlens.co). The CLI command stays `tokenlens`, the Python import stays `tokenlens`, and the version stays 0.2.0.

- Added CONTRIBUTING.md and a bug-report template.
- Added a demo video (`demo.mp4`): a real terminal run of `tokenlens count`, no API key.
- Added a link to the live browser demo on the portfolio site.
- Test suite: 56 tests passing.

## 0.2.0 — 2026-09-30

- Added `--version` to the CLI (`tokenlens --version` prints 0.2.0).
- Test suite: 46 tests passing.

## Earlier

- CLI: count, optimize, lint, guard, analyze, complete, replay, models.
- Cross-model pricing for 16 models, budget guardrails, prompt linter, log analyzer, dashboard.
- No releases were tagged before 0.2.0, so earlier changes are not listed by date here.
