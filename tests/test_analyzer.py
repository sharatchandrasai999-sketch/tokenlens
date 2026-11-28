import json
import os
import tempfile

from tokenlens.analyzer import analyze

PRICES = {"m": {"input": 1.0, "output": 2.0}}


def _log(lines):
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    with os.fdopen(fd, "w") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
    return path


def _log_raw(lines):
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    with os.fdopen(fd, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


def test_totals_and_buckets():
    path = _log(
        [
            {"id": "a", "tag": "x", "model": "m", "input_tokens": 1_000_000, "output_tokens": 0},
            {"id": "b", "tag": "y", "model": "m", "input_tokens": 0, "output_tokens": 1_000_000},
        ]
    )
    a = analyze(path, PRICES, default_model="m")
    os.remove(path)
    assert a["n_requests"] == 2
    assert a["total_cost"] == 3.0  # $1 input + $2 output
    assert a["by_tag"]["y"]["cost"] == 2.0
    assert a["top_requests"][0]["id"] == "b"  # most expensive first


def test_text_is_counted_when_no_tokens_given():
    path = _log([{"id": "c", "model": "m", "text": "hello world foo bar"}])
    a = analyze(path, PRICES, default_model="m", method="approx")
    os.remove(path)
    assert a["rows"][0]["input_tokens"] > 0


def test_malformed_line_skipped_and_reported(capsys):
    path = _log_raw(
        [
            json.dumps({"id": "a", "model": "m", "input_tokens": 1000, "output_tokens": 0}),
            "{bad json",
            json.dumps({"id": "b", "model": "m", "input_tokens": 1000, "output_tokens": 0}),
        ]
    )
    a = analyze(path, PRICES, default_model="m")
    os.remove(path)
    assert a["n_requests"] == 2
    assert a["skipped_lines"] == [2]
    err = capsys.readouterr().err
    assert "skipped 1 malformed line" in err and "lines: 2" in err


def test_good_log_has_no_skipped_lines():
    path = _log([{"id": "a", "model": "m", "input_tokens": 10, "output_tokens": 0}])
    a = analyze(path, PRICES, default_model="m")
    os.remove(path)
    assert a["skipped_lines"] == []
