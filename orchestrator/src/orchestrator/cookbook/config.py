"""What a cookbook run is given (:class:`DriverConfig`) and what it returns."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from ..data_dir import default_agents_root
from ..schema import Job
from ..store import JobStore
from .staging import toolkit_dir

TRANSCRIPTION_TOOLS = ("read_image", "evict_image", "read_file", "write_file",
                       "crop", "validate", "make_view", "report_status",
                       "send_message")
TEXT_TOOLS = ("read_file", "write_file", "find_uncertain", "report_status",
              "send_message")
# Wire-attachment cap for image stages (the 413 was base64 images, not
# tokens -- long text runs are uncapped). Text-only stages leave it unset.
IMAGE_ATTACHMENT_CAP = 10
TRACE_REVIEW_TOOLS = ("read_trace", "read_file", "write_file",
                      "report_status", "send_message")
# Validator issue kinds that need a glyph decision from a re-read agent.
GLYPH_ISSUE_KINDS = frozenset(
    {"wrong_reading", "should_give_up", "should_promote", "ranking",
     "missing_underline"})


class StageFailed(RuntimeError):
    """A stage produced no usable output; the page stops here."""


@dataclass
class DriverConfig:
    """Where a run reads and writes, which model and prompts it uses, and what it skips."""

    store: JobStore
    owner_id: str = "operator"
    model: str = "glimmer-1.5-720kctx"
    agents_root: Path = field(default_factory=default_agents_root)
    work_root: Path = Path("work")
    transcripts_dir: Path = Path("transcripts")
    pages_dir: Path = Path("pages")
    reviews_dir: Path = Path("reviews")
    toolkit: Path = field(default_factory=toolkit_dir)
    python: str = sys.executable
    venv_python: str | None = None  # for make_views.py (needs cv2/scipy)
    poll_s: float = 5.0
    skip_build: bool = False
    skip_trace_reviews: bool = False
    # Prompt variant, used for the stage prompts and the system prompt. Any
    # variant but "a" keeps its files in a subfolder (see ``variant_dirs``).
    prompts: str = "a"
    fresh: bool = False  # never reuse a finished job, e.g. to repeat a run
    # Tests inject a waiter that runs the AgentRuntime directly instead
    # of polling for the daemon scheduler to do it.
    waiter: Callable[[JobStore, str], Job] | None = None


@dataclass
class PageResult:
    """How one page went. ``ok`` is False if a stage failed, and ``error`` then says why."""

    stem: str
    ok: bool
    error: str | None = None
    jobs: dict[str, str] = field(default_factory=dict)  # stage -> job id
    verdict: str | None = None
    final_json: str | None = None
    html: str | None = None
    warnings: list[str] = field(default_factory=list)


def variant_dirs(cfg: DriverConfig) -> DriverConfig:
    """``cfg`` with a subfolder per output dir, so no variant overwrites "a"."""
    if cfg.prompts == "a":
        return cfg
    return replace(cfg, work_root=cfg.work_root / cfg.prompts,
                   transcripts_dir=cfg.transcripts_dir / cfg.prompts,
                   pages_dir=cfg.pages_dir / cfg.prompts,
                   reviews_dir=cfg.reviews_dir / cfg.prompts)
