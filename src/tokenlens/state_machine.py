"""Explicit request state machine.

The pipeline in ``pipeline.py`` already flows in a fixed order; this
module makes that order a declared graph instead of an implicit one.
Every transition is recorded in the audit trail. There is no implicit
"just set the status" anywhere in the new code.

    RECEIVED -> OPTIMIZING -> GUARDING -> CALLING -> RECORDED -> CLOSED
                                    |-> CACHED -------------> CLOSED
                                    |-> BLOCKED ------------> CLOSED
    Any state -> NEEDS_HUMAN_REVIEW -> OPTIMIZING (re-run) or CLOSED (reviewed)

``NEEDS_HUMAN_REVIEW`` is where a request lands when its cost cannot be
verified or its cache similarity sits in the ambiguous band: the system
stops and waits for a person instead of guessing.
"""

from __future__ import annotations

from enum import Enum

from .errors import InvalidTransitionError


class RequestState(str, Enum):
    RECEIVED = "RECEIVED"
    OPTIMIZING = "OPTIMIZING"
    GUARDING = "GUARDING"
    CACHED = "CACHED"
    CALLING = "CALLING"
    RECORDED = "RECORDED"
    BLOCKED = "BLOCKED"
    NEEDS_HUMAN_REVIEW = "NEEDS_HUMAN_REVIEW"
    CLOSED = "CLOSED"


ALLOWED_TRANSITIONS: dict[RequestState, set[RequestState]] = {
    RequestState.RECEIVED: {RequestState.OPTIMIZING, RequestState.NEEDS_HUMAN_REVIEW},
    RequestState.OPTIMIZING: {RequestState.GUARDING, RequestState.NEEDS_HUMAN_REVIEW},
    RequestState.GUARDING: {
        RequestState.CACHED,
        RequestState.CALLING,
        RequestState.BLOCKED,
        RequestState.NEEDS_HUMAN_REVIEW,
    },
    RequestState.CACHED: {RequestState.CLOSED, RequestState.NEEDS_HUMAN_REVIEW},
    RequestState.CALLING: {RequestState.RECORDED, RequestState.NEEDS_HUMAN_REVIEW},
    RequestState.RECORDED: {RequestState.CLOSED, RequestState.NEEDS_HUMAN_REVIEW},
    RequestState.BLOCKED: {RequestState.CLOSED},
    RequestState.NEEDS_HUMAN_REVIEW: {RequestState.OPTIMIZING, RequestState.CLOSED},
    RequestState.CLOSED: set(),
}


class RequestStateMachine:
    def __init__(self, request_id: str) -> None:
        self.request_id = request_id
        self.state = RequestState.RECEIVED
        self.audit_trail: list[str] = [f"{request_id}: RECEIVED"]

    def transition(self, to: RequestState, *, reason: str = "") -> RequestState:
        allowed = ALLOWED_TRANSITIONS[self.state]
        if to not in allowed:
            raise InvalidTransitionError(
                f"{self.request_id}: {self.state.value} -> {to.value} is not allowed "
                f"(allowed: {sorted(s.value for s in allowed) or ['none']})"
            )
        self.state = to
        self.audit_trail.append(
            f"{self.request_id}: {to.value}" + (f" ({reason})" if reason else "")
        )
        return self.state
