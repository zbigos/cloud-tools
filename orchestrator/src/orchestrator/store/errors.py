"""What the store raises. Everything is a :class:`JobError`."""

from __future__ import annotations


class JobError(Exception):
    """Base class for store errors."""


class JobNotFoundError(JobError):
    """There is no job with this id."""


class ArtifactNotFoundError(JobError):
    """There is no artifact with this id."""


class InvalidTransitionError(JobError, ValueError):
    """A job or pod can't go from its status to the new one, or someone else moved it first."""
