"""Turns the stored conversation into what is sent to the model: adds the image data."""

from __future__ import annotations

import base64
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..ml import ChatMessage
from ..paths import resolve_inside
from ..schema import Job
from ..store import JobStore
from .image_pool import load_pool


def wire_messages(store: JobStore, job: Job, workspace: Path,
                  messages: list[ChatMessage]) -> list[ChatMessage]:
    """Resolve stored image path references to data URIs for sending.

    The store keeps ``{"path": ..., "media_type": ...}`` (relative to
    the job's workspace); the backend wants a ``data:`` URL. Messages
    without path references pass through unchanged.

    Only images still in the agent's pool (see ``image_pool.py``)
    are sent as data URIs; evicted ones keep only their stored
    ``[image: path]`` marker. Without the pool every band/crop
    read stayed in the prompt forever -- a 35-image run reached a
    ~16MB request body, which the server rejects (413). The agent
    re-reads with ``read_image`` if it needs to look at an older
    image again. An image that was read more than once is sent
    once, at its latest place, or the pool would be no cap at all.
    """
    pooled = {entry["path"] for entry in load_pool(store, job) if isinstance(entry, dict) and entry}
    latest = {image["path"]: at for at, message in enumerate(messages)
              for image in message.images if "path" in image}
    out: list[ChatMessage] = []
    for at, message in enumerate(messages):
        if not message.images:
            out.append(message)
            continue
        images: list[dict[str, Any]] = []
        for image in message.images:
            if "path" in image and (image["path"] not in pooled or latest[image["path"]] != at):
                continue  # evicted, or shown again further down: marker text only
            if "path" in image:
                # Resolve again: the agent may have replaced the file with a symlink.
                try:
                    data = resolve_inside(workspace, image["path"]).read_bytes()
                except (OSError, ValueError):
                    message = replace(message, content=message.content + " [image unavailable]")
                    continue
                images.append({"url": "data:"
                                     f"{image['media_type']};base64,"
                                     + base64.b64encode(data).decode(),
                               "media_type": image["media_type"]})
            else:
                images.append(dict(image))
        out.append(replace(message, images=tuple(images)))
    return out
