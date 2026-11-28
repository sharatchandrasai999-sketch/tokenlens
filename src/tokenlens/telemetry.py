"""Structured logging and latency tracking.

Logging is structlog JSON so a request's path through the pipeline can
be followed in one line per event. Latency is tracked in-process with
p50/p95 so the benchmark harness (Phase 4) reports real numbers instead
of vibes. Nothing here imports an LLM or a tokenizer.
"""

from __future__ import annotations

import logging
import statistics
import time
from collections.abc import Iterator
from contextlib import contextmanager

import structlog

log = structlog.get_logger("tokenlens")


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO))
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        logger_factory=structlog.stdlib.LoggerFactory(),
    )


class LatencyTracker:
    """Collects latencies (ms) and reports p50/p95. Pure, no I/O."""

    def __init__(self) -> None:
        self._samples: list[float] = []

    def record(self, latency_ms: float) -> None:
        self._samples.append(latency_ms)

    def __len__(self) -> int:
        return len(self._samples)

    def _percentile(self, pct: float) -> float:
        if not self._samples:
            return 0.0
        ordered = sorted(self._samples)
        index = min(int(pct * len(ordered)), len(ordered) - 1)
        return ordered[index]

    def p50(self) -> float:
        return self._percentile(0.5)

    def p95(self) -> float:
        return self._percentile(0.95)

    def mean(self) -> float:
        return statistics.fmean(self._samples) if self._samples else 0.0


class Timer:
    """Context manager measuring wall time in milliseconds.

    ``elapsed_ms`` is initialised to 0.0 on entry so reading it inside
    the block (e.g. in an exception handler) never masks the real error.
    """

    def __init__(self) -> None:
        self.elapsed_ms: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> Timer:
        self.elapsed_ms = 0.0
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000

    def live_ms(self) -> float:
        return (time.perf_counter() - self._start) * 1000


@contextmanager
def timed(tracker: LatencyTracker) -> Iterator[Timer]:
    timer = Timer()
    with timer:
        yield timer
    tracker.record(timer.elapsed_ms)
