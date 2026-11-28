"""Typed errors. A failure is a value with a name, not a bare string."""

from __future__ import annotations


class TokenLensError(Exception):
    """Base class for every TokenLens error."""


class UnknownModelError(TokenLensError):
    """A model name is not in the loaded price table."""


class VerificationError(TokenLensError):
    """A recorded value could not be verified against its inputs."""


class InvalidTransitionError(TokenLensError):
    """The request state machine was asked for a transition it forbids."""


class UnparseableRecordError(TokenLensError):
    """A log line cannot be turned into a request record at all.

    Bad JSON, a JSON value that is not an object, non-numeric or
    negative token counts, or a line with neither text nor a token
    count. The line is skipped with its reason, never guessed at.
    """
