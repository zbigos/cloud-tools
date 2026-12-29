"""read_image, evict_image and the pool of images the model can see."""

from __future__ import annotations

import json
from pathlib import Path

from agent_helpers import ml_job, scripted_runtime
from orchestrator.agent.wire import wire_messages
from orchestrator.ml import MLJobSpec
from orchestrator.schema import JobStatus
from orchestrator.store import JobStore


def save_image(path: Path) -> None:
    from PIL import Image  # optional: only two tests here need it
    Image.new("RGB", (8, 8), (200, 180, 140)).save(path)


def test_image_pool_slots_evict_and_wire(tmp_path: Path) -> None:
    """read_image fills pool slots; only pooled images go out as data URIs."""
    store = JobStore(tmp_path / "jobs.db")
    replies = [
        json.dumps({"tool": "read_image",
                    "args": {"path": "a.jpg", "slot": 1, "comment": "band 0"}}),
        json.dumps({"tool": "read_image",
                    "args": {"path": "b.jpg", "slot": 2, "comment": "zoom of band 0"}}),
        json.dumps({"tool": "evict_image", "args": {"slots": [1, 2]}}),
        json.dumps({"final": "pool managed"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    job = store.create_job(MLJobSpec(prompt="look", model="glimmer-1.5"),
                           owner_id="operator")
    ws = tmp_path / "agents" / job.id / "workspace"
    ws.mkdir(parents=True)
    for name in ("a.jpg", "b.jpg"):
        save_image(ws / name)
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    # After eviction, the wire copy of the history carries no data URIs.
    wire = wire_messages(store, store.get_job(job.id), ws, store.get_ml_context(job.id).messages)
    assert all(not m.images for m in wire)
    # Pool state persisted (both slots free now).
    assert store.get_ml_context(job.id).state["image_pool"] == [None] * 10


def test_an_image_read_twice_is_sent_once(tmp_path: Path) -> None:
    """Else the pool caps nothing, and long runs hit the server's size limit."""
    read = [json.dumps({"tool": "read_image", "args": {"path": "a.jpg", "slot": slot}}) for slot in (1, 2)]
    evict = json.dumps({"tool": "evict_image", "args": {"all": True}})
    store, _, runtime = scripted_runtime(tmp_path, [read[0], evict, *read, json.dumps({"final": "seen"})])
    job = store.create_job(MLJobSpec(prompt="look", model="glimmer-1.5"), owner_id="operator")
    ws = tmp_path / "agents" / job.id / "workspace"
    ws.mkdir(parents=True)
    save_image(ws / "a.jpg")
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    history = store.get_ml_context(job.id).messages
    assert sum(len(m.images) for m in history) == 3
    sent = [len(m.images) for m in wire_messages(store, job, ws, history) if m.content.startswith("[image: a.jpg]")]
    assert sent == [0, 0, 1]


def test_image_pool_full_and_slot_conflict(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    replies = []
    for i in range(11):  # 11th read must fail: pool is 10
        replies.append(json.dumps({"tool": "read_image",
                                   "args": {"path": f"{i}.jpg"}}))
    replies.append(json.dumps({"final": "hit the pool limit"}))
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    job = store.create_job(MLJobSpec(prompt="look", model="glimmer-1.5"),
                           owner_id="operator")
    ws = tmp_path / "agents" / job.id / "workspace"
    ws.mkdir(parents=True)
    for i in range(11):
        save_image(ws / f"{i}.jpg")
    assert runtime.run(job.id).status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(job.id).messages
               if m.name == "read_image"]
    assert "pool is full" in results[-1].content
    assert sum(1 for m in store.get_ml_context(job.id).messages
               if m.name == "read_image" and '"ok": true' in m.content) == 10


def test_max_trajectory_attachments_caps_pool(tmp_path: Path) -> None:
    replies = []
    for i in range(3):
        replies.append(json.dumps({"tool": "write_file",
                                   "args": {"path": f"img{i}.jpg",
                                            "content": "not really a jpeg"}}))
    replies += [
        json.dumps({"tool": "read_image", "args": {"path": "img0.jpg"}}),
        json.dumps({"tool": "read_image", "args": {"path": "img1.jpg"}}),
        json.dumps({"tool": "read_image", "args": {"path": "img2.jpg"}}),
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    job = ml_job(store, allowed_tools=("write_file", "read_image"),
                  max_trajectory_attachments=2)
    done = runtime.run(job.id)
    assert done.status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(done.id).messages
               if m.name == "read_image"]
    assert "trajectory attachment cap" in results[2].content


def test_read_image_reread_warning(tmp_path: Path) -> None:
    replies = [
        json.dumps({"tool": "write_file",
                    "args": {"path": "band.jpg", "content": "x"}}),
        json.dumps({"tool": "read_image", "args": {"path": "band.jpg"}}),
        json.dumps({"tool": "read_image", "args": {"path": "band.jpg"}}),
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    done = runtime.run(ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(done.id).messages
               if m.name == "read_image"]
    assert "warning" not in results[0].content
    assert "duplicate view" in results[1].content


def test_read_image_occupied_slot_relocates_to_free_slot(tmp_path: Path) -> None:
    """Naming an occupied slot with a free slot elsewhere relocates
    instead of erroring, and the result reports the swap."""
    replies = [
        json.dumps({"tool": "write_file",
                    "args": {"path": "a.jpg", "content": "fake"}}),
        json.dumps({"tool": "write_file",
                    "args": {"path": "b.jpg", "content": "fake"}}),
        json.dumps({"tool": "read_image",
                    "args": {"path": "a.jpg", "slot": 1, "comment": "first"}}),
        json.dumps({"tool": "read_image",
                    "args": {"path": "b.jpg", "slot": 1, "comment": "second"}}),
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    done = runtime.run(ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(done.id).messages
               if m.name == "read_image"]
    assert '"slot": 1' in results[0].content
    assert "relocated" in results[1].content
    assert '"requested_slot": 1' in results[1].content
    assert '"occupied_by": "a.jpg"' in results[1].content
    assert '"slot": 2' in results[1].content
    pool = store.get_ml_context(done.id).state["image_pool"]
    assert pool[0]["path"] == "a.jpg" and pool[1]["path"] == "b.jpg"


def test_read_image_batch_places_all_in_one_call(tmp_path: Path) -> None:
    """{"paths": [...]} loads several images in one turn, in order."""
    replies = [
        json.dumps({"tool": "write_file",
                    "args": {"path": "a.jpg", "content": "fake"}}),
        json.dumps({"tool": "write_file",
                    "args": {"path": "b.jpg", "content": "fake"}}),
        json.dumps({"tool": "write_file",
                    "args": {"path": "c.jpg", "content": "fake"}}),
        json.dumps({"tool": "read_image", "args": {"paths": [
            {"path": "a.jpg", "slot": 1, "comment": "first"},
            "b.jpg",
            {"path": "c.jpg", "slot": 3, "comment": "third"},
        ]}}),
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    done = runtime.run(ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(done.id).messages
               if m.name == "read_image"]
    assert len(results) == 1  # one tool result for the whole batch
    assert '"placed": 3' in results[0].content
    assert '"slot": 1' in results[0].content
    assert '"slot": 2' in results[0].content  # b.jpg took the first free slot
    assert '"slot": 3' in results[0].content
    pool = store.get_ml_context(done.id).state["image_pool"]
    assert [e["path"] if e else None for e in pool[:3]] == ["a.jpg", "b.jpg", "c.jpg"]
    # Each image landed as its own user message for the next turn.
    user_images = [m for m in store.get_ml_context(done.id).messages
                   if m.role == "user" and m.images]
    assert len(user_images) == 3


def test_read_image_batch_partial_failure_and_relocation(tmp_path: Path) -> None:
    """A missing file fails only its entry; an occupied slot relocates."""
    replies = [
        json.dumps({"tool": "write_file",
                    "args": {"path": "a.jpg", "content": "fake"}}),
        json.dumps({"tool": "write_file",
                    "args": {"path": "b.jpg", "content": "fake"}}),
        json.dumps({"tool": "read_image", "args": {"path": "a.jpg", "slot": 1}}),
        json.dumps({"tool": "read_image", "args": {"paths": [
            {"path": "b.jpg", "slot": 1},      # occupied by a.jpg -> relocate
            {"path": "missing.jpg"},            # no such file
        ]}}),
        json.dumps({"final": "done"}),
    ]
    store, backend, runtime = scripted_runtime(tmp_path, replies)
    done = runtime.run(ml_job(store).id)
    assert done.status is JobStatus.SUCCEEDED
    results = [m for m in store.get_ml_context(done.id).messages
               if m.name == "read_image"]
    batch = results[1].content
    assert '"relocated"' in batch and '"requested_slot": 1' in batch
    assert '"slot": 2' in batch
    assert "no such file: missing.jpg" in batch
    assert '"placed": 1' in batch
    pool = store.get_ml_context(done.id).state["image_pool"]
    assert pool[0]["path"] == "a.jpg" and pool[1]["path"] == "b.jpg"
