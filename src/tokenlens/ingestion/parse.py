"""Parse raw JSONL log lines into RequestRecords.

Mirrors the analyzer's old ``_entry_tokens`` behaviour (tokens counted
from text when absent, default model when absent) but fails loudly and
precisely instead of crashing the caller: every unusable line raises
``UnparseableRecordError`` naming the problem.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from ..errors import UnparseableRecordError
from ..models import RequestRecord
from ..tokenizer import approx_tokens


@dataclass
class SkippedLine:
    line_no: int
    reason: str


@dataclass
class IngestResult:
    records: list[RequestRecord] = field(default_factory=list)
    skipped: list[SkippedLine] = field(default_factory=list)


def parse_log_line(
    line: str, *, line_no: int = 0, default_model: str = "gpt-4o-mini"
) -> RequestRecord:
    """Parse one JSONL line into a RequestRecord.

    Raises UnparseableRecordError for: bad JSON, a JSON value that is
    not an object, non-numeric or negative token counts, or a line with
    neither text nor a token count. An unknown model is NOT a parse
    error: the record is built and verification fails it later.
    """
    try:
        entry = json.loads(line)
    except json.JSONDecodeError as exc:
        raise UnparseableRecordError(f"line {line_no}: not valid JSON ({exc.msg})") from exc
    if not isinstance(entry, dict):
        raise UnparseableRecordError(
            f"line {line_no}: JSON value is a {type(entry).__name__}, not an object"
        )
    try:
        if "input_tokens" in entry:
            input_tokens = int(entry["input_tokens"])
        elif entry.get("text") is not None:
            input_tokens = approx_tokens(str(entry["text"]))
        else:
            input_tokens = None
        output_tokens = int(entry.get("output_tokens", 0))
    except (TypeError, ValueError) as exc:
        raise UnparseableRecordError(
            f"line {line_no}: token counts are not numbers ({exc})"
        ) from exc
    if (input_tokens is not None and input_tokens < 0) or output_tokens < 0:
        raise UnparseableRecordError(f"line {line_no}: negative token count")
    if input_tokens is None and entry.get("text") is None:
        raise UnparseableRecordError(f"line {line_no}: neither text nor input_tokens to count from")
    recorded = entry.get("recorded_cost_usd")
    return RequestRecord(
        request_id=str(entry.get("id", f"line-{line_no}")),
        tag=str(entry.get("tag", "untagged")),
        model=str(entry.get("model", default_model)),
        text=str(entry["text"]) if entry.get("text") is not None else None,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        recorded_cost_usd=Decimal(str(recorded)) if recorded is not None else None,
    )


def ingest_log(path: str | Path, *, default_model: str = "gpt-4o-mini") -> IngestResult:
    """Read a JSONL log file. Returns records plus every skipped line
    with its reason. Blank lines are ignored, not skipped.
    """
    result = IngestResult()
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                result.records.append(
                    parse_log_line(line, line_no=line_no, default_model=default_model)
                )
            except UnparseableRecordError as exc:
                result.skipped.append(SkippedLine(line_no=line_no, reason=str(exc)))
    return result
