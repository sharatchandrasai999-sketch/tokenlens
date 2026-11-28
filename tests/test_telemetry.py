"""Telemetry: latency tracker percentiles and the timer."""

from __future__ import annotations

import time

from tokenlens.telemetry import LatencyTracker, Timer, timed


def test_empty_tracker_reports_zero() -> None:
    tracker = LatencyTracker()
    assert len(tracker) == 0
    assert tracker.p50() == 0.0
    assert tracker.p95() == 0.0
    assert tracker.mean() == 0.0


def test_percentiles() -> None:
    tracker = LatencyTracker()
    for ms in (1.0, 2.0, 3.0, 4.0, 5.0):
        tracker.record(ms)
    assert tracker.p50() == 3.0
    assert tracker.p95() == 5.0
    assert tracker.mean() == 3.0


def test_timer_measures_and_exposes_live_value() -> None:
    with Timer() as timer:
        assert timer.elapsed_ms == 0.0
        time.sleep(0.01)
        assert timer.live_ms() > 0.0
    assert timer.elapsed_ms > 0.0


def test_timed_context_records() -> None:
    tracker = LatencyTracker()
    with timed(tracker):
        time.sleep(0.005)
    assert len(tracker) == 1
    assert tracker.p50() > 0.0
