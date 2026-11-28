"""Ingestion: turn raw log lines into typed request records.

This is where messy input meets the system, and where it is stopped.
A line that cannot be parsed (bad JSON, a JSON array, non-numeric or
negative tokens, neither text nor a token count) raises
``UnparseableRecordError`` with a reason. Callers skip the line and
record the reason; nothing is guessed, and nothing crashes the run.
"""

from .parse import IngestResult, ingest_log, parse_log_line

__all__ = ["IngestResult", "ingest_log", "parse_log_line"]
