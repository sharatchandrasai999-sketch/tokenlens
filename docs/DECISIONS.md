# Decisions

Architecture Decision Records for the production-grade rebuild
(Phases 1–5). Earlier history lives in the git log and CHANGELOG.md.

## ADR-001: Decimal money in all new code

**Decision:** Every new schema and every verification rule uses
`Decimal` for money. The legacy `pricing.cost` still returns float
and its callers are untouched in Phase 1.

**Why:** cost math decides whether a call is blocked and whether a
bill reconciles. Float wobble of a fraction of a cent is acceptable
in a displayed estimate and unacceptable in a guard decision. The
migration of `pricing.cost` itself is Phase 3 work, done with the
test suite watching.

## ADR-002: Explicit request state machine

**Decision:** The pipeline's flow is a declared graph
(`state_machine.py`): RECEIVED → OPTIMIZING → GUARDING → CACHED /
CALLING → RECORDED → CLOSED, with BLOCKED and NEEDS_HUMAN_REVIEW as
first-class states. Transitions are validated and audit-trailed.

**Why:** the v0.2.0 pipeline already flows in this order, but only
implicitly, in `if` branches. A declared graph makes illegal states
unrepresentable and gives every request an audit trail a reviewer
can read.

## ADR-003: Pydantic v2 schemas as the boundary

**Decision:** `models/schemas.py` defines the shapes that cross
boundaries (request records, cost breakdowns, guard decisions,
pipeline results, verification verdicts). Phase 1 defines and tests
them; Phase 3 makes the pipeline and CLI return them.

**Why:** bare dicts are how a wrong key or a mistyped cost slips
through. The schemas are the contract the benchmark (Phase 4) and
the API (Phase 5) are written against.

## ADR-004: Verification before trust

**Decision:** Every recorded value is re-derived from its inputs
before it is trusted: cost from tokens and prices, token count from
text, ledger totals from entries, cache hits from similarity bands.
Failures carry a kind (`integrity`, `policy`, `ambiguity`) and route
to NEEDS_HUMAN_REVIEW instead of being swallowed or papered over.

**Why:** TokenLens exists to catch money mistakes. A tool that
reports its own numbers without checking them is the thing it was
built to replace.

## ADR-005: Deterministic-first, LLM last

**Decision:** The pipeline runs fully offline by default (mock
model, hashing embedder, approx estimator). Real model calls and
real embeddings stay behind optional extras (`anthropic`,
`sentence-transformers`, `tiktoken`).

**Why:** the repo must be clonable, testable, and demonstrable with
no key and no downloads. A reviewer should be able to run the whole
test suite and the benchmark on a clean machine.

## ADR-006: Decimal cost authority, float display

**Decision:** `pricing.cost_decimal` is the single cost authority:
Decimal throughout, raising `UnknownModelError` instead of a silent
$0.00. `pricing.cost` (float) is kept for display paths and delegates
to `cost_decimal`, so the two can never disagree. The pipeline,
guard estimate, and verification all use `cost_decimal`; the
analyzer's totals and the terminal tables keep floats.

**Why:** Phase 1 left `cost` returning float with a `KeyError` for
unknown models — a silent $0.00 in the analyzer and a crash-prone
error type in the pipeline. ADR-001 promised the migration in
Phase 3; the split keeps the decision path exact while the display
path stays simple.

## ADR-007: Ambiguous cache similarity routes to review, hit or miss

**Decision:** The pipeline runs the cache-band check on every cache
lookup. A similarity in [0.87, 0.92) routes the request to
NEEDS_HUMAN_REVIEW whether the lookup would have been a hit or a
miss. The review reason names the similarity and the band.

**Why:** the failure the band exists for is serving the wrong
answer, and a miss in the band is the same confusion one call away:
the next near-duplicate may cross the threshold. The conservative
choice is one review now instead of a wrong answer served later,
and it matches the Phase 2 ground truth for the ambiguous cases
exactly, so the benchmark can check it.

## ADR-008: Ingestion is the extraction layer; no LLM extractor

**Decision:** TokenLens has no LLM extraction step. The input is
already structured log text, so the extraction layer is the
deterministic parser in `ingestion/`: a line becomes a typed
`RequestRecord` or is skipped with a named reason. The parser never
guesses; `UnparseableRecordError` carries the line number and the
cause.

**Why:** the prompt's extraction mandate exists to turn messy
unstructured input into typed records. For a cost tool whose inputs
are JSONL logs, a deterministic parser does that job exactly, with
no model cost and no hallucinated fields. An LLM extractor here
would be the toy wrapper the prompt forbids. The same parser feeds
the analyzer, the replay command, and the verify command, so all
three agree on what "unusable" means.

## ADR-009: SQLite persistence, Postgres is a one-file swap

**Decision:** the API stores every pipeline result in SQLite
(stdlib `sqlite3`, one table, `data/tokenlens.db`). The store
(`store.py`) owns all SQL; nothing else in the codebase knows which
database it is.

**Why:** at this scale one file is enough, it needs no server, and
the schema is a single table with no joins. If the project ever
needs concurrent writers or a hosted database, the swap is
`RequestStore` alone — the routes, the pipeline, and the dashboard
all talk to its methods, never to SQL.

## ADR-010: Review approval proceeds as the system proposed

**Decision:** approving a review does not mean "looks fine, carry
on" — it executes the exact pending action the pipeline recorded.
A cache-ambiguity review serves the cached answer (status becomes
`cached`, the estimated cost is saved); a verification-failure
review records the spend (status becomes `ok`, the cost is booked).
Denying closes the review without proceeding: no call, no spend,
no cache write. A review can be decided exactly once.

**Why:** a review queue that only says "ok" and leaves the request
in limbo is a second inbox, not a control. Binding the decision to
the pending action makes the human the last check on a concrete
outcome, and the audit trail records who decided what and when.
Reviews with nothing to proceed with (an unknown model) have no
pending action, so approving one changes nothing — the only honest
action is to fix the model name and re-run.
