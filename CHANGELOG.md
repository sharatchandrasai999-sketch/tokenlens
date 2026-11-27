# Changelog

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
