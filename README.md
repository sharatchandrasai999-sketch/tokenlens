# 🔎 TokenLens

[![CI](https://github.com/sharatchandrasai999-sketch/tokenlens/actions/workflows/ci.yml/badge.svg)](https://github.com/sharatchandrasai999-sketch/tokenlens/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License](https://img.shields.io/github/license/sharatchandrasai999-sketch/tokenlens)

**Count tokens and see what an LLM request costs — *before* you spend.** Plus a
log analyzer that answers the question every team eventually asks: *where is our
token budget actually going?*

| | |
|---|---|
| ▶️ **Live demo** | [sharatchandrasai999-sketch.github.io/tokenlens](https://sharatchandrasai999-sketch.github.io/tokenlens/) (runs this repo's real Python code in your browser) |
| 🎬 **Video** | [demo.mp4](demo.mp4), a real terminal run with no API key |
| 💻 **Code** | this repo, `src/tokenlens/` |
| 📏 **Proof** | `docs/BENCHMARK.md`, `docs/FAILURE_ANALYSIS.md` |

| Benchmark (55 cases, 15 adversarial) | Baseline | TokenLens |
|---|---|---|
| Verdict accuracy | 54.5% | **100%** |
| Unsafe approvals | 21 | **1** |
| Cost savings | | **96.9%** |
| Tests | | **138 passing** |

> **Status:** v0.2.0 working (138 tests). The production-grade
> rebuild is **complete — all 5 phases done**: architecture &
> scaffolding, messy-data pipeline (55 cases, 15 adversarial), the
> core engine (typed pipeline results, complexity routing, Decimal
> cost authority, verification gates, `tokenlens verify`), the
> benchmark (optimised 100% verdict accuracy vs baseline 54.5%, 21
> unsafe approvals down to 1, 96.9% cost savings), and the API +
> dashboard (SQLite persistence, human review queue, Prometheus
> metrics). See `docs/ARCHITECTURE.md`, `docs/DECISIONS.md`,
> `docs/DATA.md`, `docs/BENCHMARK.md`, and
> `docs/FAILURE_ANALYSIS.md`. The v0.2.0 CLI, pipeline, and
> dashboard below keep working; the pipeline now returns typed
> results instead of bare dicts.

## How it works

```mermaid
flowchart TD
    A[CLI / API / TokenSaver] -->|RequestStateMachine| B[Optimize<br/>trim / route / cap]
    B --> C{Budget guard}
    C -- BLOCK --> X[Stop: over budget]
    C -- OK / WARN --> D{Semantic cache}
    D -- hit --> F[Answer at $0]
    D -- miss --> E[Model call<br/>offline mock or Anthropic]
    E --> V[Verify<br/>cost math, token count,<br/>ledger sums, cache band]
    F --> V
    V -- pass --> OK[Result + audit trail]
    V -- any failure --> H[NEEDS_HUMAN_REVIEW]
```

| Step | What happens |
|---|---|
| 1. Optimize | three separately measured levers: trim structural waste, route to the cheapest adequate model, cap output length |
| 2. Guard | estimate the cost; warn or block against per-request and daily limits |
| 3. Cache | skip requests already answered; hit rate and false-hit rate are both measured |
| 4. Call | offline mock by default, real Anthropic API with `--provider anthropic` |
| 5. Verify | re-check cost math and token counts; any failure goes to human review |

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Architecture & scaffolding | Done |
| 2 | Messy data pipeline & ground truth | Done — 55 cases, 15 adversarial |
| 3 | Core engine, cost router & verification | Done — 116 tests |
| 4 | Automated benchmark & failure analysis | Done — 100% optimised accuracy, 96.9% savings |
| 5 | Recruiter-ready UI & API | Done — 138 tests, live smoke test passed |

```bash
tokenlens count    --text "Summarize this contract in plain English." --output-tokens 200
tokenlens optimize --text "..." --task classify --default-model claude-sonnet
tokenlens lint     --text "..." --task classify --model claude-sonnet   # flag waste before sending
tokenlens guard    --text "..." --model gpt-4o --per-request-limit 0.01  # block over-budget calls
tokenlens analyze  data/sample_log.jsonl
tokenlens complete --text "What is the capital of France?"   # full live pipeline (mock by default)
tokenlens replay   data/sample_log.jsonl                     # show the cache saving money
tokenlens models
```

Runs with **no API key and no downloads** — it ships with a fast offline token
estimator and plugs into the exact `tiktoken` tokenizer with one optional install.

![TokenLens pricing one request across 16 models](tokenlens_demo.png)

## Demo

A real terminal run, no API key — the exact command at the top of this page:

![TokenLens demo video](demo.mp4)

Or try it live in your browser, no install: [TokenLens live demo](https://sharatchandrasai999-sketch.github.io/tokenlens/)


---

## Why this exists

Tokens are an invisible cost. You don't see what a prompt will cost until after
you've sent it, and at scale the bill creeps up with no clear culprit. TokenLens
makes the invisible visible in two ways:

- **Before a call:** paste text, get the token count and the cost on every model,
  side by side, so you can see (for example) that the cheapest option is 25x
  cheaper than the priciest for the same request.
- **After many calls:** point it at a log of requests and it breaks the spend down
  by model and by *type of work* — revealing things like "chat is 2 of 10 requests
  but 75% of the cost." That's the insight that actually saves money.

## What it does

- **Token counting** — exact via `tiktoken` (GPT cl100k reference) when installed,
  or a pure-Python estimate that works offline. It always tells you which it used.
- **Cost-per-model table** — the same request priced across every model in your
  config, cheapest first, with the cost multiplier called out.
- **Token optimization** — `optimize` applies three independent, separately-measured
  levers: **trim** structural waste, **route** to the cheapest adequate model, and
  **cap** output length. Each lever's saving is reported on its own, so you know
  *what* worked, not just that the total went down.
- **Prompt linter** — `lint` flags wasteful patterns *before* you send (oversized
  input, uncapped output, an expensive model on a trivial task) with a concrete fix
  for each. High-severity findings exit non-zero, so it can gate a pipeline.
- **Budget guard** — `guard` estimates a call's cost and **warns or blocks** when it
  would cross a per-request or daily limit, with a local ledger that tracks the
  day's running spend. This is the piece that makes precaution real, not implied.
- **Semantic cache** — skip paying for a request you've effectively answered before.
  Swappable embedder (real sentence-transformers, or an offline fallback), and a
  threshold eval that measures hit rate **and** false-hit rate — because serving a
  confidently-wrong cached answer is the failure that matters.
- **Live pipeline** — `complete` runs a real request through the whole chain:
  optimize the prompt, **guard** the budget (block if it busts a limit), check the
  **semantic cache** (a hit costs nothing), and only call the model on a miss. The
  model call is swappable: an offline mock by default, or the real Anthropic API
  with `--provider anthropic`. `replay` runs a whole log through it and shows the
  cache turning repeat traffic into $0 calls. This is what makes it a *system*, not
  just advice.
- **Log analysis** — totals plus breakdowns by model and by tag, and the most
  expensive requests, so you know exactly what to optimize.
- **Editable pricing** — prices live in `prices.json`, not the code, because rates
  change. Update one file and every number updates.
- **CLI + dashboard + tests + CI.**

## Install

```bash
pip install tokenlens-cli
tokenlens --version   # prints 0.2.0
```

From source instead:

```bash
pip install -e ".[dev,app]"        # or: make install
make test                          # 56 passing tests

tokenlens count --text "your prompt here" --output-tokens 200
tokenlens analyze data/sample_log.jsonl
streamlit run src/tokenlens/app.py
```

For exact token counts (recommended on your own machine, needs internet once):

```bash
pip install -e ".[exact]"
tokenlens count --text "..." --method tiktoken
```

## The request log format

`analyze` reads JSONL where each line is one request. Any of these fields work:

```json
{"id": "r06", "tag": "chat", "model": "claude-sonnet", "text": "...", "output_tokens": 900}
{"id": "r03", "tag": "classify", "model": "gpt-4o-mini", "input_tokens": 12, "output_tokens": 3}
```

Give it `text` and it counts the tokens for you; give it `input_tokens` and it uses
them directly. `tag` lets you group spend by kind of work.

## Use it in your own LLM code

TokenLens isn't just a CLI — it's importable. Wrap the function you already use to
call your model, and every call is optimized, budget-guarded, and cached:

```python
from tokenlens import TokenSaver

def my_llm(prompt, model, max_tokens):
    ...  # your real Anthropic/OpenAI call -> returns the answer string
    return answer

saver = TokenSaver(my_llm, default_model="claude-sonnet", per_request_limit=0.05)

answer = saver("Summarize this contract.", task="summarize")
print(saver.stats())   # {'calls':1, 'cache_hits':0, 'total_saved':..., ...}
```

Or as a decorator:

```python
from tokenlens import save_tokens

@save_tokens(default_model="claude-sonnet", per_request_limit=0.05)
def my_llm(prompt, model, max_tokens):
    return answer
```

And if the *shortage* is context length (prompt too long for the model), shrink it
to fit a token budget:

```python
from tokenlens import fit_context
prompt, trimmed = fit_context(long_prompt, max_tokens=8000)
```

A runnable example lives in [`examples/use_in_your_code.py`](examples/use_in_your_code.py).

## Project layout

```
tokenlens/
├── prices.json                 # editable per-model prices (USD per 1M tokens)
├── data/sample_log.jsonl       # example request log to analyze
├── src/tokenlens/
│   ├── tokenizer.py            # token counting: tiktoken + offline estimate
│   ├── pricing.py              # load prices, cost math
│   ├── analyzer.py             # aggregate a request log
│   ├── optimizer.py            # trim / route / cap - measured per lever
│   ├── linter.py               # flag wasteful patterns before sending
│   ├── budget.py               # warn/block over-budget calls + spend ledger
│   ├── cache.py                # semantic cache (disk-persistent) + threshold eval
│   ├── pipeline.py             # live pipeline: guard -> optimize -> cache -> model -> verify -> record
│   ├── integrations.py         # TokenSaver / @save_tokens - drop into your own code
│   ├── report.py               # terminal tables (ASCII)
│   ├── cli.py                  # 9 commands: count, optimize, lint, guard, analyze, complete, replay, models, verify
│   ├── app.py                  # Streamlit dashboard
│   ├── config.py               # (Phase 1) settings: every threshold in one place
│   ├── errors.py               # (Phase 1) typed errors
│   ├── telemetry.py            # (Phase 1) structlog + p50/p95 latency tracking
│   ├── state_machine.py        # (Phase 1) explicit request state machine + audit trail
│   ├── models/schemas.py       # (Phase 1) Pydantic v2 schemas; money is Decimal
│   ├── verification/           # (Phase 1) deterministic rules: cost math, token count, ledger, cache band
│   ├── ingestion/              # (Phase 3) messy log lines -> typed records or skipped with a reason
│   ├── routing/                # (Phase 3) complexity score + tier router
│   └── api/                    # (Phase 1) FastAPI app factory; /health only for now
├── evals/                      # (Phase 2) 55 benchmark cases; runner lands in Phase 4
├── scripts/                    # (Phase 2) messy-data generator
├── docs/                       # (Phase 1) ARCHITECTURE.md, DECISIONS.md (ADRs), DATA.md
├── tests/                      # pytest, 20 files covering every module
└── .github/workflows/ci.yml    # tests + lint + typecheck + CLI smoke test on every push
```

## Honest notes

- The PyPI name is `tokenlens-cli`, not `tokenlens`: that name is already taken on PyPI by an unrelated LLM-tracking SDK (tokenlens.co). This project is not that SDK. The command is still `tokenlens` and the import is still `tokenlens`, so do not install this alongside that SDK — both use the same import name.

- The offline estimator is an **approximation** (a character-and-word blend
  calibrated to typical English; expect roughly ±15% vs exact BPE). For real
  numbers, install `tiktoken` and use `--method tiktoken`.
- `tiktoken`'s `cl100k_base` is a widely-used **reference** tokenizer (GPT-4/3.5).
  Other model families tokenize a little differently, so treat counts as close
  estimates for cost planning, not a billing guarantee.
- The prices in `prices.json` are **examples and will go stale** — update them to
  current provider rates before trusting the dollar figures. The tooling is the
  point; the numbers are yours to keep current.
- The semantic cache's **offline embedder** (hashing) catches near-identical and
  lightly-varied prompts, not deep paraphrases. Install `sentence-transformers` and
  use the real embedder for semantic matching. Either way, the threshold eval is
  there so you can pick a cutoff from measured hit/false-hit rates rather than guess.
- The live pipeline runs end-to-end **offline with a mock model** (so the repo is
  clonable and testable with no key). The real `--provider anthropic` path is wired
  to the correct API shape; run it once with your own key to confirm your setup —
  "I tested it myself" beats "it should work."

## API & dashboard (Phase 5)

Run the pipeline as a service:

```bash
tokenlens serve            # http://127.0.0.1:8000
```

Open the dashboard at `http://127.0.0.1:8000/dashboard`: metrics
cards, a run-a-request form, the review queue with Approve/Deny,
and recent requests with full detail. Every request is stored in
SQLite (`data/tokenlens.db`) with its full payload and review
state. The API:

| Endpoint | What it does |
| --- | --- |
| `POST /v1/requests/complete` | Run a prompt through the pipeline |
| `GET /v1/requests` | List recent requests (status filter) |
| `GET /v1/requests/{id}` | One request, full detail |
| `GET /v1/review-queue` | Requests awaiting human review |
| `POST /v1/requests/{id}/review` | Approve or deny a pending review |
| `GET /v1/metrics` | Totals, cache rate, latency, pending reviews |
| `GET /metrics` | Prometheus exposition |

Approving a review executes the pending action the pipeline
recorded: a cache-ambiguity review serves the cached answer, a
verification-failure review records the spend. Denying closes the
review without proceeding. A review can be decided exactly once.

## Roadmap

- TTL expiry on cached answers so stale responses age out.
- More per-model exact tokenizers (not just the GPT reference).
- A persistent cache so the API's cache survives a restart.

## License

MIT — see [LICENSE](LICENSE).

## About

**TokenLens** is an open-source toolkit for seeing and controlling what LLM requests cost — before you spend. It's built and maintained by [Sharat Chandra Sai Boddu](https://github.com/sharatchandrasai999-sketch), an AI engineer with a master's in Artificial Intelligence who works on the practical side of LLMs: cost, evaluation, and the guardrails that make models shippable.

- Portfolio: [sharatchandrasai999-sketch.github.io](https://sharatchandrasai999-sketch.github.io)
- Email: sharatchandrasai999@gmail.com
- Found a bug or have a feature in mind? Open an issue — everything gets read.














