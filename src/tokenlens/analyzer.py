"""Analyze a log of LLM requests to show where the tokens (and money) go.

Input: a JSONL file where each line is one request, with any of:
  - "text"          : the prompt text (tokens counted for you), OR
  - "input_tokens"  : precounted input tokens (used if no text)
  - "output_tokens" : output tokens (default 0)
  - "model"         : model name (falls back to default_model)
  - "tag"           : a label like "summarize" / "classify" / "chat"
  - "id"            : optional identifier

Output: totals plus breakdowns by model and by tag, and the most
expensive requests - the view that answers "what is actually driving my bill?"

Phase 3: parsing moved to ``ingestion``. Lines that cannot be parsed
(bad JSON, a JSON array, non-numeric or negative tokens) are skipped
with a recorded reason instead of crashing the run. An unknown model
still prices at $0.00 here for backwards compatibility; run
``tokenlens verify`` to catch it — that is the verification layer's job.
"""

from __future__ import annotations

import sys
from collections import defaultdict

from .ingestion import ingest_log
from .pricing import cost


def analyze(path: str, prices: dict, default_model: str, method: str = "auto") -> dict:
    ingested = ingest_log(path, default_model=default_model)
    rows = []
    for record in ingested.records:
        inp = record.input_tokens or 0
        out = record.output_tokens
        c = cost(inp, out, record.model, prices) if record.model in prices else 0.0
        rows.append(
            {
                "id": record.request_id,
                "tag": record.tag,
                "model": record.model,
                "input_tokens": inp,
                "output_tokens": out,
                "total_tokens": inp + out,
                "cost": c,
            }
        )
    skipped = [s.line_no for s in ingested.skipped]
    if skipped:
        print(
            f"warning: skipped {len(skipped)} malformed line(s) in {path} "
            f"(lines: {', '.join(str(n) for n in skipped)})",
            file=sys.stderr,
        )

    total_cost = sum(r["cost"] for r in rows)
    total_tokens = sum(r["total_tokens"] for r in rows)

    by_model = defaultdict(lambda: {"requests": 0, "tokens": 0, "cost": 0.0})
    by_tag = defaultdict(lambda: {"requests": 0, "tokens": 0, "cost": 0.0})
    for r in rows:
        for key, bucket in ((r["model"], by_model), (r["tag"], by_tag)):
            bucket[key]["requests"] += 1
            bucket[key]["tokens"] += r["total_tokens"]
            bucket[key]["cost"] += r["cost"]

    top = sorted(rows, key=lambda r: r["cost"], reverse=True)[:5]

    return {
        "n_requests": len(rows),
        "total_tokens": total_tokens,
        "total_cost": total_cost,
        "avg_cost": total_cost / len(rows) if rows else 0.0,
        "skipped_lines": skipped,
        "skipped_reasons": {str(s.line_no): s.reason for s in ingested.skipped},
        "by_model": dict(by_model),
        "by_tag": dict(by_tag),
        "top_requests": top,
        "rows": rows,
    }
