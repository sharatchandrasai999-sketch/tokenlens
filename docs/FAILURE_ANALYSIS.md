# Failure Analysis (Phase 4)

Five real failure modes the benchmark measures, each with evidence
from the 55-case dataset, root cause, mitigation, and the test that
guards it. Nothing here is hypothetical: every mode has a case ID.

## 1. Stale prices billed at old rates

**Evidence:** TL-028 records $0.0240024 for a gpt-4o-mini request
whose true cost is $0.01200120 (the old rate was double the current
one). TL-031 is the same shape on claude-sonnet. The baseline
approved both and would have recorded the wrong cost.

**Root cause:** the v0.2.0 path trusts the recorded cost. Nothing
re-derives it from tokens and prices.

**Mitigation:** the cost-math check recomputes every recorded cost
from tokens and the current price table and fails on any difference
over $0.01. Both cases route to review in the optimised path.

**Guarding test:** `tests/test_generate_messy_data.py` (engine
agreement with ground truth); benchmark catch rate for `cost_math`:
12/12.

## 2. Unknown model priced at $0.00

**Evidence:** TL-023–TL-027 (typos like `gpt-4o-mni`, a retired
model, a blank model). The baseline priced all five at $0.00 and
approved them. A $0.00 price is not a price; it is a missing price.

**Root cause:** the old fallback `cost(...) if model in prices else
0.0` turns an unknown model into a free one.

**Mitigation:** `cost_decimal` raises `UnknownModelError`, and
verification fails any record whose model cannot be priced. All
five route to review.

**Guarding test:** `tests/test_pricing.py::test_unknown_model_raises`;
benchmark catch rate for `cost_math`: 12/12 (the unknown-model
cases fail it).

## 3. The analyzer crashes on malformed lines

**Evidence:** 4 of 55 cases crash the baseline: TL-015 (neither
text nor token count — `KeyError`), TL-017 (truncated JSON),
TL-018 (`input_tokens: "abc"` — `ValueError`), TL-021 (a JSON
array — `AttributeError` on `.get()`). One bad line used to kill
the whole run.

**Root cause:** unguarded `json.loads`, `int()`, and `.get()` in
the log-parsing path.

**Mitigation:** the ingestion parser (`ingestion/parse.py`) turns
each line into a typed record or raises `UnparseableRecordError`
with the line number and cause. The run continues; the line is
skipped with its reason, and the case goes to review.

**Guarding test:** `tests/test_ingestion.py`, including the two
Phase 2 crash cases run through the new parser.

## 4. False cache hit on near-duplicates (the one optimised failure)

**Evidence:** TL-045. Stored prompt: "What is the price of
gpt-4o-mini per 1M input tokens?" Query: "What is the price of
gpt-4o per 1M input tokens?" The hashing embedder scores them
0.923, above the 0.92 threshold, so the optimised path serves the
gpt-4o-mini answer to a gpt-4o question. It is the optimised
path's only unsafe approval (1 of 55).

**Root cause:** character 3-gram hashing cannot distinguish a
one-token difference in a short prompt. `mini` vs nothing is a
small fraction of the shared 3-grams.

**Mitigation:** none shipped. The honest options are a higher
threshold (loses true hits), the sentence-transformers embedder
(already an optional extra, not the default), or a token-overlap
guard on short prompts. This is a product decision, not a bug to
hide: the dataset records the false hit, the benchmark counts it,
and this section names it.

**Guarding test:**
`tests/test_generate_messy_data.py::test_cache_poison_documents_the_false_hit`;
benchmark `false_hits == 1`, cache accuracy 8/9.

## 5. Retry storm blows the daily limit one request at a time

**Evidence:** TL-042. Thirty-four identical gpt-4o lines at
$0.03002 each — every one under the $0.05 per-request limit, but
$1.02068 in total against a $1.00 daily limit. The baseline
approved all 34.

**Root cause:** the per-request guard never accumulates spend
across a batch, so a storm that is cheap per request is invisible
until the bill arrives.

**Mitigation:** the optimised path sums the batch and guards the
aggregate, so the case is DENY. (The live pipeline's ledger does
the same across calls in one process.)

**Guarding test:** benchmark — TL-042 is DENY in the optimised
path and APPROVE in the baseline.

## Known trade-off: complexity routing can upcharge one request

Not a failure of correctness, but a cost behaviour worth naming.
TL-040 is a `chat` request on gpt-4o-mini with 75,000 output
tokens. Complexity 0.65 (chat base 0.5, +0.10 for the long output,
+0.05 approx counting) routes it to the mid tier, mistral-large:
recorded-model cost $0.04500120, routed-model cost $0.4500160 —
10x, because mistral-large's output rate is 10x gpt-4o-mini's.
The router optimises for capability, not minimum cost, and the
output-size term alone can push a request up a tier.

The benchmark total hides this instance (the prompt repeats and
hits the cache), so it is recorded here rather than in the table.
Options: cap the routed model at the recorded model's price when
the recorded model is already adequate, or shrink the output-size
term. Left as a product decision for now.

## Design consequence: in-band misses are reviewed, not answered

TL-043 (Austria/Australia, similarity 0.901) and TL-046 (0.916)
sit in the ambiguous band. The optimised path routes both to
review instead of answering fresh from the model. That is ADR-007
working as designed — a trade of human time for confidence — and
the benchmark's ground-truth verdict counts both as REVIEW. If
that trade ever feels too cautious, the fix is to review only
in-band similarities that would otherwise be served, not every
in-band lookup.
