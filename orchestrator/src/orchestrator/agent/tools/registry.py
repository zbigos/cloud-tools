"""Every tool an agent can have: its name, the function behind it, its limits, its doc.

The doc is what system prompt "a" says about the tool. Variant "b" has its own in
``system_prompts/b_tools.md``. Limits are bound to the function with ``partial``. Two are not
here because they belong to a job or a runtime: the size of the image pool
(``image_pool.py``) and the default timeout of ``exec`` (``AgentRuntime``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from . import crop, files, images, jobs, reports, review, shell, toolkit, traces
from .context import ToolContext


@dataclass(frozen=True)
class Tool:
    """One tool. ``run`` takes the context and the agent's arguments, which nobody has checked yet."""

    name: str
    run: Callable[[ToolContext, dict[str, Any]], dict[str, Any]]
    doc: str


# In the order in which the system prompt lists them.
_ALL = (
    Tool("write_file", files.write_file, """write_file {"path": ..., "content": ..., "append": false} -- writes a
  file under /workspace (overwrites by default; pass "append": true to
  add to an existing file). One-shot or appends cost the same history;
  a truncated write keeps a valid prefix you can read back and extend."""),
    Tool("read_file", files.read_file, """read_file {"path": ..., "start_line": N, "max_lines": M} -- read a text
  file. Long files are truncated at 8000 chars; when the result has
  "truncated": true, call again with "start_line": <next_start_line>
  to continue from where you left off ("offset" works as an alias)."""),
    Tool("read_image", images.read_image, """read_image {"path": ..., "slot": N, "comment": "..."} -- view an
  image file under /workspace (jpg, png, webp). Images live in a
  10-slot pool you manage: pass "slot" (1-10) to place one, or omit
  it to take the first free slot, and a "comment" saying what it is
  (e.g. "band 3, lines 5-6"). If a named slot is occupied and another
  is free, the image is placed in the free slot instead and the
  result says so ("relocated"). Only pooled images are visible, so keep
  related views together (a wide band and its zoom in neighbouring
  slots). To view several related images at once use
  {"paths": [{"path": ..., "slot": N, "comment": "..."}, ...]} -- each
  entry is placed independently and the result reports every slot, so
  batch the overview sweep or L/R halves of one band; read single
  images when you need to react to one before choosing the next.
  Reading an 11th image fails -- evict first. Results report the pool."""),
    Tool("evict_image", images.evict_image, """evict_image {"slots": [1, 4, 7]} or {"all": true} -- remove pooled
  images. Evict in ONE batch call, not one by one: each eviction
  changes the prompt prefix and costs a full re-evaluation of the
  context. Re-read with read_image to look at an evicted image again."""),
    Tool("read_trace", partial(traces.read_trace, inline_chars=1500), """read_trace {"job_id": ..., "format": "text"|"json"} -- read another
  agent job's trace from the database (its persisted conversation:
  every action, tool result and status report, plus the raw-reply
  reasoning trace per turn). Use spans to fetch only what you need
  instead of paging through a dump: {"start_turn": N, "end_turn": M}
  slices the reasoning trace, {"start_message": N, "end_message": M}
  slices the conversation (both 1-based, inclusive). The full trace
  is also written to traces/<job_id>.<ext> in your workspace; the
  inline result is truncated. Use it to review what a previous agent
  did and where it got confused."""),
    Tool("crop", partial(crop.crop, timeout_s=300.0), """crop {"band": N} -- 1:1 crop of whole band N (0-based, from
  meta.json) into work/<stem>/crops; {"line": K} for one detected
  text line K (per-line geometry in meta.json); or
  {"specs": [...]} to batch several in one deskew pass (specs may use
  {"name", "band": N} or {"name", "line": K}). Optional "pad"
  (default 40) and "out_dir". Use it instead of shelling out to
  crop.py -- the coordinates still come only from meta.json."""),
    Tool("validate", partial(toolkit.validate, timeout_s=300.0), """validate {"path": ..., "strict": false} -- structural check of a
  transcription JSON (counts, confidence percentages, errors). The
  file must have been read back with read_file after your last
  write before validate will run. Pass "promotions" to cross-check a
  promotion log against the crop manifest and your read history."""),
    Tool("find_uncertain", review.find_uncertain, """find_uncertain {"path": ...} -- list the uncertain words in a
  transcription JSON with their recipe/section/line/word_index,
  text and candidates, plus status counts. Use it instead of paging
  through the whole file to find what needs resolving."""),
    Tool("make_view", partial(toolkit.make_view, timeout_s=300.0), """make_view {"path": ..., "kind": "binarize"|"invert"|"contrast"} --
  a secondary double-check view of an image (writes
  <name>.<kind>.jpg). Double-checks only; the grayscale crop is the
  primary evidence."""),
    Tool("exec", shell.exec_command, """exec {"command": ..., "timeout_s": 60} -- run a shell command inside
  the sandbox. Keep commands short and bounded."""),
    Tool("report_status", reports.report_status, """report_status {"message": ..., "progress_pct": 0-100} -- report
  progress; use it often."""),
    Tool("send_message", reports.send_message, """send_message {"message": ..., "to": "operator"} -- message the operator."""),
    Tool("spawn_cpu_job", jobs.spawn_cpu_job, """spawn_cpu_job {"spec": {...CPUJobSpec...}} -- run a job on a real
  machine. Use shape "cpu3c-2" (cheapest) and image "python:3.12-slim",
  e.g. {"shape": "cpu3c-2", "image": "python:3.12-slim",
  "command": "python3 raytracer.py --width 6400 --height 900 ...",
  "upload": ".", "downloads": [{"remote": "band0.ppm", "local": "band0.ppm"}],
  "disk_gb": 10, "lifetime": "terminate_when_done"}. The spec is
  validated before the job is created; poll with job_status. Submit all
  independent parts first, then wait. Relative upload/download paths are
  relative to your workspace: the runtime uploads your workspace and
  downloads results back into it. Have your workload print
  "PROGRESS <pct>" lines (integer 0-100) to stdout as it advances: the
  executor parses them, updates the job's progress, and notifies
  subscribers. Best-effort -- a job without them stays at 0% until it
  finishes."""),
    # Two generations below a root job: root -> child -> grandchild, which may not spawn.
    Tool("spawn_ml_job", partial(jobs.spawn_ml_job, max_depth=2), """spawn_ml_job {"spec": {...MLJobSpec...}, "name": "..."} -- delegate a
  sub-task to another agent. The spec needs at least {"prompt": ...,
  "model": ...} (the serving preset, e.g. "glimmer-1.5-720kctx"); set
  "max_turns" to bound the child. The child gets its OWN isolated
  workspace and this same tool set, so put everything it needs -- the
  goal, the context so far, the exact output file to write -- in its
  prompt; it cannot see your files. For a long prompt, write it to a
  file first with write_file and pass
  {"spec": {...without "prompt"...}, "prompt_file": "child_prompt.txt"}
  instead: the runtime reads the file, so big prompts never need
  escaping inside JSON. When the child finishes successfully,
  its workspace files are copied into your "children/<job_id>/" and you
  can read them with read_file. Poll with job_status. Nesting is capped
  (two ML generations below you at most)."""),
    Tool("job_status", partial(jobs.job_status, max_wait_s=60.0, summary_chars=5000), """job_status {"job_id": ..., "wait_s": 30} -- status/progress of a job you spawned.
  Pass "wait_s" (up to 60) to block inside the tool and get the
  status after the wait -- one turn instead of thirty polls. Prefer
  wait_s over polling every turn."""),
)

TOOLS = {tool.name: tool for tool in _ALL}
TOOL_NAMES = tuple(TOOLS)
