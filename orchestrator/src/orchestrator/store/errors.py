"""What the store raises. Everything is a :class:`JobError`."""

from __future__ import annotations


class JobError(Exception):
    """Base class for store errors."""


class JobNotFoundError(JobError):
    pass


class ArtifactNotFoundError(JobError):
    pass


class InvalidTransitionError(JobError, ValueError):
    pass
