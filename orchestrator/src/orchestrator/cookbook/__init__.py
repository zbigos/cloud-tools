"""Cookbook transcription pipeline on top of the ML-agent runtime.

Port of the handoff bundle (``HANDOFF.md`` / ``DELEGATION.md``): prep
(deterministic) -> transcription ML job -> resolve ML job ->
apply_resolutions (deterministic) -> validator ML job -> build
(deterministic), plus trace-review ML jobs that inspect earlier
stages' traces via the ``read_trace`` tool (database values only).

Stages are ML jobs with structured tools only (``read_image``,
``crop``, ``validate``, ``make_view``, ``read_file``, ``write_file``,
...) -- no shell access. The driver in :mod:`.driver` creates the
jobs; the daemon's scheduler and ``AgentRuntime`` drive them.
"""

from .staging import prepare_hook

__all__ = ["prepare_hook"]
