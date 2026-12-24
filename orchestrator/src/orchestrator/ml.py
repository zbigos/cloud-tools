"""Agent jobs: the definition, and the conversation (context) that a run resumes from."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .schema import (
    JobKind,
    JobSpec,
    _check_keys,
    _from_list,
    _jsonable,
    _require_nonempty,
    _require_positive,
)


# "a" is the original wording and the default. The texts are in ``agent/``.
PROMPT_VARIANTS = ("a", "b")


@dataclass(frozen=True)
class ChatMessage:
    """One message of an agent's conversation."""

    role: str  # system | user | assistant | tool
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    created_at: str | None = None  # ISO time the message was appended (store stamps it)
    # Attached images, in two forms:
    #   stored: {"path": <workspace-relative path>, "media_type": "image/jpeg"}
    #           -- what the store persists; the runtime resolves the path
    #           against the job's workspace before sending.
    #   wire:   {"url": "data:image/jpeg;base64,...", "media_type": "image/jpeg"}
    #           -- what HttpChatBackend serializes as an image_url part.
    images: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.role not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"ChatMessage.role must be system/user/assistant/tool, got {self.role!r}")
        if not isinstance(self.content, str):
            raise ValueError(f"ChatMessage.content must be a string, got {self.content!r}")
        for image in self.images:
            if not isinstance(image, dict) or not ("path" in image or "url" in image) \
                    or not isinstance(image.get("media_type"), str):
                raise ValueError(
                    f"ChatMessage.images entries must be dicts with a 'path' or 'url' "
                    f"and a 'media_type', got {image!r}")

    def to_dict(self) -> dict[str, Any]:
        """The fields as JSON types."""
        return _jsonable(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChatMessage":
        """Raises ``ValueError`` for unknown or missing fields."""
        _check_keys(data, {"role", "content", "name", "tool_call_id", "images",
                           "created_at"},
                    {"role", "content"}, "ChatMessage")
        return cls(role=data["role"], content=data["content"],
                   name=data.get("name"), tool_call_id=data.get("tool_call_id"),
                   images=tuple(data.get("images", [])),
                   created_at=data.get("created_at"))


@dataclass
class MLContext:
    """Everything needed to resume an ML job: conversation, summary, state.

    The definition in :class:`MLJobSpec` carries the *initial* context; the
    store keeps the *current* one in its own table and bumps ``version``
    on every update, so a resumed run fetches the latest, not the original.
    """
    job_id: str | None = None
    messages: list[ChatMessage] = field(default_factory=list)
    summary: str | None = None
    state: dict[str, Any] = field(default_factory=dict)
    version: int = 0

    def __post_init__(self) -> None:
        if self.version < 0:
            raise ValueError(f"version must be >= 0, got {self.version!r}")

    @classmethod
    def empty(cls, job_id: str | None = None) -> "MLContext":
        """A context without messages."""
        return cls(job_id=job_id)

    def to_dict(self) -> dict[str, Any]:
        """The fields as JSON types."""
        return _jsonable(self)

    def to_json(self) -> str:
        """What the store keeps. :meth:`from_json` reads it back."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MLContext":
        """Raises ``ValueError`` for unknown fields. All fields are optional."""
        _check_keys(data, {"job_id", "messages", "summary", "state", "version"},
                    set(), "MLContext")
        return cls(job_id=data.get("job_id"),
                   messages=_from_list(data.get("messages", []), ChatMessage, "messages"),
                   summary=data.get("summary"),
                   state=dict(data.get("state", {})),
                   version=data.get("version", 0))

    @classmethod
    def from_json(cls, text: str) -> "MLContext":
        """Like :meth:`from_dict`, from text."""
        return cls.from_dict(json.loads(text))


@dataclass(frozen=True)
class MLJobSpec(JobSpec):
    """An agent job: a prompt for an ML model, plus how it may work.

    The agent runtime drives the agent with ``prompt`` / ``system_prompt``;
    ``allowed_tools`` declares what it may use, e.g. ``("cpu_job",)`` to
    spawn CPU jobs as child jobs. Empty means all tools.
    ``inputs`` are artifact ids (see the store) the job should receive.

    This is just the agent spec. Several ML jobs may share one serving pod,
    so there is no cap on model cost and no lifetime here: pod assignment
    and termination are properties of the :class:`~orchestrator.pods.Pod`
    the orchestrator attaches the job to (see ``JobStore.assign_pod``).
    """
    prompt: str
    model: str                       # serving preset / model name, e.g. "glimmer-1.5-1.8Mctx"
    system_prompt: str | None = None
    max_turns: int | None = None
    # Cap on image attachments sent on the wire in one request (the
    # agent's image-pool size). The 413 that killed a real cookbook run
    # was ~16MB of base64 images accumulating in the trajectory, not
    # the token count -- so cap attachments, not prompt_tokens, and
    # leave long (500k-token) text runs free. None = IMAGE_POOL_SIZE.
    max_trajectory_attachments: int | None = None
    allowed_tools: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()     # artifact ids
    output_dir: str | None = None    # host dir for the job's outputs
    prompt_variant: str = "a"        # which built-in system prompt (see PROMPT_VARIANTS)
    context: MLContext = field(default_factory=MLContext)
    # What the CPU pods started by this agent and its descendants may cost together,
    # not counting the pod the model runs on. None: the default_agent_budget_usd setting.
    budget_usd: float | None = None

    @property
    def kind(self) -> JobKind:
        """Always ``JobKind.ML``."""
        return JobKind.ML

    def __post_init__(self) -> None:
        _require_nonempty(self.prompt, "prompt")
        _require_nonempty(self.model, "model")
        if self.max_turns is not None:
            _require_positive(self.max_turns, "max_turns")
        if self.max_trajectory_attachments is not None:
            _require_positive(self.max_trajectory_attachments,
                              "max_trajectory_attachments")
        if self.budget_usd is not None and (isinstance(self.budget_usd, bool) or not isinstance(
                self.budget_usd, (int, float)) or not 0 < self.budget_usd < float("inf")):
            raise ValueError(f"budget_usd must be a positive number of dollars, got {self.budget_usd!r}")
        if self.prompt_variant not in PROMPT_VARIANTS:
            raise ValueError(f"prompt_variant must be one of {PROMPT_VARIANTS}, "
                             f"got {self.prompt_variant!r}")

    def to_dict(self) -> dict[str, Any]:
        """All fields as JSON types, defaults included."""
        return _jsonable(self)

    def to_json(self) -> str:
        """What the store keeps. :meth:`from_json` reads it back."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MLJobSpec":
        """Raises ``ValueError`` for unknown or missing fields and bad values."""
        _check_keys(data,
                    {"prompt", "model", "system_prompt", "max_turns",
                     "max_trajectory_attachments", "allowed_tools",
                     "inputs", "output_dir", "prompt_variant", "context", "budget_usd"},
                    {"prompt", "model"}, "MLJobSpec")
        return cls(
            prompt=data["prompt"], model=data["model"],
            system_prompt=data.get("system_prompt"),
            max_turns=data.get("max_turns"),
            max_trajectory_attachments=data.get("max_trajectory_attachments"),
            allowed_tools=tuple(data.get("allowed_tools", [])),
            inputs=tuple(data.get("inputs", [])),
            output_dir=data.get("output_dir"),
            prompt_variant=data.get("prompt_variant", "a"),
            context=MLContext.from_dict(data["context"]) if "context" in data else MLContext(),
            budget_usd=data.get("budget_usd"),
        )

    @classmethod
    def from_json(cls, text: str) -> "MLJobSpec":
        """Like :meth:`from_dict`, from text."""
        return cls.from_dict(json.loads(text))
