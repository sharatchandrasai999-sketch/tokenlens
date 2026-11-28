"""CLI verify command: exit 0 on a clean log, exit 1 on failures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tokenlens.cli import main

CASES_DIR = Path(__file__).resolve().parent.parent / "evals" / "cases"


def _write_log(tmp_path, lines: list[str]) -> Path:
    path = tmp_path / "log.jsonl"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_verify_clean_log_exits_zero(tmp_path, capsys):
    path = _write_log(
        tmp_path,
        [
            json.dumps(
                {
                    "id": "a",
                    "tag": "chat",
                    "model": "gpt-4o-mini",
                    "text": "hello world foo bar",
                    "input_tokens": 5,
                    "output_tokens": 5,
                    "recorded_cost_usd": "0.00000375",
                }
            )
        ],
    )
    main(["verify", str(path)])
    out = capsys.readouterr().out
    assert "1/1 passed" in out


def test_verify_stale_price_exits_one(tmp_path, capsys):
    case = json.loads((CASES_DIR / "TL-028.json").read_text())
    path = _write_log(tmp_path, case["log_lines"])
    with pytest.raises(SystemExit) as exc:
        main(["verify", str(path)])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "[FAIL]" in out and "cost_math" in out


def test_verify_unusable_lines_exit_one(tmp_path, capsys):
    case = json.loads((CASES_DIR / "TL-018.json").read_text())
    path = _write_log(tmp_path, case["log_lines"])
    with pytest.raises(SystemExit) as exc:
        main(["verify", str(path)])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "[SKIP]" in out
