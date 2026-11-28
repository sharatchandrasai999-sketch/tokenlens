"""Request state machine: declared transitions, audit trail, rejections."""

from __future__ import annotations

import pytest

from tokenlens.errors import InvalidTransitionError
from tokenlens.state_machine import RequestState, RequestStateMachine


def test_happy_path_cache_hit() -> None:
    sm = RequestStateMachine("r-1")
    assert sm.state == RequestState.RECEIVED
    sm.transition(RequestState.OPTIMIZING)
    sm.transition(RequestState.GUARDING)
    sm.transition(RequestState.CACHED, reason="similarity 0.98")
    sm.transition(RequestState.CLOSED)
    assert sm.state == RequestState.CLOSED
    assert sm.audit_trail[0] == "r-1: RECEIVED"
    assert any("CACHED (similarity 0.98)" in entry for entry in sm.audit_trail)


def test_happy_path_call() -> None:
    sm = RequestStateMachine("r-2")
    for state in (
        RequestState.OPTIMIZING,
        RequestState.GUARDING,
        RequestState.CALLING,
        RequestState.RECORDED,
        RequestState.CLOSED,
    ):
        sm.transition(state)
    assert sm.state == RequestState.CLOSED


def test_blocked_path() -> None:
    sm = RequestStateMachine("r-3")
    sm.transition(RequestState.OPTIMIZING)
    sm.transition(RequestState.GUARDING)
    sm.transition(RequestState.BLOCKED, reason="over per-request limit")
    sm.transition(RequestState.CLOSED)
    assert sm.state == RequestState.CLOSED


def test_review_round_trip() -> None:
    sm = RequestStateMachine("r-4")
    sm.transition(RequestState.OPTIMIZING)
    sm.transition(RequestState.NEEDS_HUMAN_REVIEW, reason="cost unverifiable")
    sm.transition(RequestState.OPTIMIZING)
    sm.transition(RequestState.GUARDING)
    sm.transition(RequestState.CALLING)
    sm.transition(RequestState.RECORDED)
    sm.transition(RequestState.CLOSED)
    assert sm.state == RequestState.CLOSED


def test_illegal_transitions_rejected() -> None:
    sm = RequestStateMachine("r-5")
    with pytest.raises(InvalidTransitionError):
        sm.transition(RequestState.CLOSED)  # RECEIVED -> CLOSED is not allowed
    with pytest.raises(InvalidTransitionError):
        sm.transition(RequestState.CALLING)  # RECEIVED -> CALLING is not allowed
    sm.transition(RequestState.OPTIMIZING)
    sm.transition(RequestState.GUARDING)
    sm.transition(RequestState.BLOCKED)
    sm.transition(RequestState.CLOSED)
    with pytest.raises(InvalidTransitionError):
        sm.transition(RequestState.RECEIVED)  # CLOSED is terminal
