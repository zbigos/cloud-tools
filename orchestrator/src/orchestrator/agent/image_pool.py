"""The images an agent can see: a fixed number of numbered slots per job.

Only images in the pool are sent to the model (see ``wire.py``). That cap, not any
token budget, is what keeps a request below the server's body-size limit. The pool is
``ctx.state["image_pool"]``, a list with ``None`` for a free slot. The agent fills and
frees slots with the tools in ``tools/images.py``.
"""

from __future__ import annotations

from typing import Any

from ..schema import Job
from ..store import JobStore

# Slots of a job that doesn't set ``max_trajectory_attachments``.
IMAGE_POOL_SIZE = 10

Pool = list[dict[str, Any] | None]  # an entry has "path", "media_type" and "comment"


def pool_size(job: Job) -> int:
    """How many images ``job`` may have in view at once."""
    size = getattr(job.spec, "max_trajectory_attachments", None)
    return size if isinstance(size, int) and size > 0 else IMAGE_POOL_SIZE


def load_pool(store: JobStore, job: Job) -> Pool:
    """A copy of the job's pool. It is empty again if the job's pool size has changed."""
    size = pool_size(job)
    pool = store.get_ml_context(job.id).state.get("image_pool")
    if not isinstance(pool, list) or len(pool) != size:
        return [None] * size
    return list(pool)


def save_pool(store: JobStore, job_id: str, pool: Pool) -> None:
    """Replace the job's pool. The model sees the change from its next turn on."""
    ctx = store.get_ml_context(job_id)
    ctx.state["image_pool"] = pool
    store.set_ml_context(job_id, ctx)


def pool_summary(pool: Pool) -> list[dict[str, Any]]:
    """The occupied slots as a tool result shows them, numbered from 1."""
    return [{"slot": i + 1, "path": e["path"], "comment": e.get("comment") or ""}
            for i, e in enumerate(pool) if isinstance(e, dict) and e]
