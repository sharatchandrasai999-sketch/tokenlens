"""Ingestion: messy log lines become records or are skipped with a reason."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from tokenlens.errors import UnparseableRecordError
from tokenlens.ingestion import ingest_log, parse_log_line

TMP = Path(__file__).resolve().parent


def _write_log(tmp_path, lines: list[str]) -> Path:
    path = tmp_path / "log.jsonl"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_parse_clean_line():
    record = parse_log_line(
        '{"id": "r1", "tag": "chat", "model": "gpt-4o-mini", '
        '"text": "hello world", "input_tokens": 5, "output_tokens": 10, '
        '"recorded_cost_usd": "0.0001"}',
        line_no=1,
    )
    assert record.request_id == "r1"
    assert record.input_tokens == 5
    assert record.recorded_cost_usd == Decimal("0.0001")


def test_parse_counts_tokens_from_text_when_absent():
    record = parse_log_line(
        '{"id": "r1", "model": "gpt-4o-mini", "text": "hello world foo bar"}',
        line_no=1,
    )
    assert record.input_tokens is not None and record.input_tokens > 0
    assert record.model == "gpt-4o-mini"
    assert record.tag == "untagged"


def test_parse_numeric_string_tokens():
    record = parse_log_line(
        '{"id": "r1", "model": "gpt-4o-mini", "text": "hi", "input_tokens": "120"}',
        line_no=1,
    )
    assert record.input_tokens == 120


@pytest.mark.parametrize(
    "line",
    [
        '{"id": "x", "model": "gpt-4o-mini", "text": "cut off',  # bad JSON
        "[1, 2, 3]",  # JSON array, not an object
        '{"id": "x", "model": "gpt-4o-mini", "text": "hi", "input_tokens": "abc"}',
        '{"id": "x", "model": "gpt-4o-mini", "text": "hi", "input_tokens": -5}',
        '{"id": "x", "model": "gpt-4o-mini", "output_tokens": 10}',  # no text, no tokens
    ],
)
def test_parse_rejects_unusable_lines(line):
    with pytest.raises(UnparseableRecordError):
        parse_log_line(line, line_no=1)


def test_unknown_model_is_a_record_not_a_parse_error():
    # Verification fails it later; ingestion must not swallow it.
    record = parse_log_line(
        '{"id": "r1", "model": "gpt-4o-mni", "text": "hi", "input_tokens": 5}',
        line_no=1,
    )
    assert record.model == "gpt-4o-mni"


def test_ingest_log_skips_with_reasons(tmp_path):
    path = _write_log(
        tmp_path,
        [
            '{"id": "a", "model": "gpt-4o-mini", "text": "hello", "input_tokens": 5}',
            "{bad json",
            '{"id": "b", "model": "gpt-4o-mini", "text": "hi", "input_tokens": "abc"}',
            "[1, 2]",
            '{"id": "c", "model": "gpt-4o-mini", "text": "world", "input_tokens": 7}',
        ],
    )
    result = ingest_log(path)
    assert [r.request_id for r in result.records] == ["a", "c"]
    assert [s.line_no for s in result.skipped] == [2, 3, 4]
    assert all(s.reason for s in result.skipped)


def test_phase2_crash_cases_now_skip(tmp_path):
    # TL-018 (non-numeric tokens) and TL-021 (JSON array) crashed the old analyzer.
    cases_dir = Path(__file__).resolve().parent.parent / "evals" / "cases"
    lines = []
    for cid in ("TL-018", "TL-021"):
        case = json.loads((cases_dir / f"{cid}.json").read_text())
        lines.extend(case["log_lines"])
    path = _write_log(tmp_path, lines)
    result = ingest_log(path)
    assert result.records == []
    assert len(result.skipped) == 2
