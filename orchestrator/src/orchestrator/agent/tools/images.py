"""The ``read_image`` and ``evict_image`` tools: which images the agent has in view.

The slots themselves are in ``image_pool.py``. ``ctx.state["image_reads"]`` remembers every
image the agent has opened; the promotion check in ``review.py`` relies on it.
"""

from __future__ import annotations

from typing import Any

from ...ml import ChatMessage
from ...paths import resolve_guest
from ..image_pool import Pool, load_pool, pool_size, pool_summary, save_pool
from .context import ToolContext

_IMAGE_MEDIA_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                      ".png": "image/png", ".webp": "image/webp"}


def _place_image(ctx: ToolContext, pool: Pool, path: str, slot: Any,
                 comment: str) -> tuple[dict[str, Any], bool]:
    """Place one image in ``pool`` (mutated in place).

    Returns ``(result, placed)``; ``placed`` is True only when a new
    pool entry was written (the caller then attaches the image as a
    user message). An occupied named slot relocates to the first free
    slot instead of failing; only a truly full pool errors.
    """
    try:
        target, rel = resolve_guest(ctx.workspace, path)
    except ValueError as e:
        return {"error": str(e), "path": path}, False
    media_type = _IMAGE_MEDIA_TYPES.get(target.suffix.lower())
    if media_type is None:
        return {"error": f"not a viewable image: {path!r} "
                         f"(supported: {', '.join(sorted(_IMAGE_MEDIA_TYPES))})",
                "path": rel}, False
    if not target.is_file():
        return {"error": f"no such file: {path}", "path": rel}, False
    size = pool_size(ctx.job)
    free = [i for i, e in enumerate(pool) if not (isinstance(e, dict) and e)]
    relocated_from: int | None = None
    relocated_over: str | None = None
    if slot is not None:
        try:
            slot = int(slot)
        except (TypeError, ValueError):
            return {"error": f"slot must be an integer 1..{size}",
                    "path": rel}, False
        if not 1 <= slot <= size:
            return {"error": f"slot must be 1..{size}, got {slot}",
                    "path": rel}, False
        existing = pool[slot - 1]
        if isinstance(existing, dict) and existing and existing.get("path") == rel:
            return {"ok": True, "path": rel, "slot": slot,
                    "note": "already in the pool; no change"}, False
        if isinstance(existing, dict) and existing:
            if not free:
                return {"error": f"slot {slot} already holds {existing['path']} "
                                 f"and the image pool is full ({size}/{size}) -- "
                                 "evict some slots with evict_image first, "
                                 "several at once, not one by one (each "
                                 "single eviction breaks the cached prompt "
                                 "prefix and costs a full re-evaluation). "
                                 f"Current pool: {pool_summary(pool)}",
                        "path": rel}, False
            relocated_from, relocated_over = slot, existing["path"]
            slot = free[0] + 1
    else:
        if not free:
            return {"error": f"image pool is full ({size}/{size}) -- "
                             f"trajectory attachment cap. Evict some slots "
                             "with evict_image first -- evict several at "
                             "once, not one by one (each single eviction "
                             "breaks the cached prompt prefix and costs a "
                             "full re-evaluation). "
                             f"Current pool: {pool_summary(pool)}",
                    "path": rel}, False
        slot = free[0] + 1
    pool[slot - 1] = {"path": rel, "media_type": media_type,
                      "comment": str(comment or "")}
    result: dict[str, Any] = {"ok": True, "path": rel, "slot": slot,
            "bytes": target.stat().st_size, "media_type": media_type,
            "note": f"image in pool slot {slot}; visible from your next turn"}
    if relocated_from is not None:
        result["relocated"] = {"requested_slot": relocated_from,
                               "occupied_by": relocated_over}
        result["note"] = (f"requested slot {relocated_from} already held "
                          f"{relocated_over}, so this image went into free "
                          f"slot {slot} instead; visible from your next turn")
    return result, True


def read_image(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """Read one image, or a batch via ``paths``.

    Batch entries are path strings or ``{"path", "slot", "comment"}``
    dicts; each is placed independently (a missing file or full pool
    fails only that entry), then every placed image is attached as
    its own user message in order. The batch result reports each
    placement so the agent can tell the images apart by slot.
    """
    if isinstance(args.get("paths"), list):
        items: list[dict[str, Any]] = []
        for entry in args["paths"]:
            if isinstance(entry, str):
                items.append({"path": entry})
            elif isinstance(entry, dict) and "path" in entry:
                items.append(entry)
            else:
                items.append({"_invalid": entry})
        batch = True
    elif "path" in args:
        items = [args]
        batch = False
    else:
        return {"error": "read_image needs 'path' or a list of 'paths'"}

    pool = load_pool(ctx.store, ctx.job)
    results: list[dict[str, Any]] = []
    placed: list[tuple[str, str, int]] = []  # (path, media_type, slot)
    for item in items:
        if "_invalid" in item:
            results.append({"error": f"invalid read_image entry: {item['_invalid']!r} "
                                     "(expected a path string or a dict with 'path')"})
            continue
        result, was_placed = _place_image(
            ctx, pool, str(item["path"]),
            item.get("slot"), str(item.get("comment") or ""))
        results.append(result)
        if was_placed:
            placed.append((result["path"], result["media_type"], result["slot"]))
    if placed:
        save_pool(ctx.store, ctx.job.id, pool)
        _warn_about_rereads(ctx, [rel for rel, _media, _slot in placed], results)
        # Attach each image as its own user message so it lands in the
        # next turn's context; the inline result only confirms them.
        for rel, media_type, slot in placed:
            ctx.store.append_message(ctx.job.id, ChatMessage(
                "user", f"[image: {rel}] (pool slot {slot})",
                images=({"path": rel, "media_type": media_type, "slot": slot},)))
    if not batch:
        result = results[0]
        if "error" not in result:
            result["pool"] = pool_summary(pool)
        return result
    return {"ok": all(r.get("ok") for r in results),
            "images": results,
            "placed": len(placed),
            "note": (f"{len(placed)} of {len(results)} image(s) placed; "
                     "visible from your next turn") if placed
                    else "no images placed",
            "pool": pool_summary(pool)}


def _warn_about_rereads(ctx: ToolContext, placed: list[str], results: list[dict[str, Any]]) -> None:
    """Add a warning to the result of every image that shows the agent nothing new.

    Reading the same path again with no crop in between is a duplicate view (measured:
    same band twice, same 9-band batch twice). Crop work resets the counter.
    """
    context = ctx.store.get_ml_context(ctx.job.id)
    reads = dict(context.state.get("image_reads", {}))
    crop_count = int(context.state.get("crop_count", 0))
    for rel in placed:
        if reads.get(rel) == crop_count:
            for result in results:
                if result.get("path") == rel and result.get("ok"):
                    result["warning"] = (
                        f"re-reading {rel} with no crop in between -- "
                        "this is a duplicate view. If you need it "
                        "again, crop a different region or use "
                        "make_view; do not re-read the same file to "
                        "re-see the same pixels.")
        reads[rel] = crop_count
    context.state["image_reads"] = reads
    ctx.store.set_ml_context(ctx.job.id, context)


def evict_image(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """Evict pooled images. Batch evictions in ONE call.

    Each eviction changes the prompt prefix, so evicting one image
    at a time makes the server re-evaluate the prompt on every
    turn. Evict several slots together (or {"all": true}) so the
    prefix breaks only once.
    """
    size = pool_size(ctx.job)
    pool = load_pool(ctx.store, ctx.job)
    if args.get("all"):
        wanted = list(range(1, size + 1))
    elif args.get("slots") is not None:
        try:
            wanted = [int(s) for s in args["slots"]]
        except (TypeError, ValueError):
            return {"error": f"slots must be a list of integers 1..{size}"}
    elif args.get("slot") is not None:
        try:
            wanted = [int(args["slot"])]
        except (TypeError, ValueError):
            return {"error": f"slot must be an integer 1..{size}"}
    else:
        return {"error": "evict_image needs 'slots' (list), 'slot' (int), or 'all': true"}
    evicted, free = [], []
    for slot in wanted:
        if not 1 <= slot <= size:
            return {"error": f"slot must be 1..{size}, got {slot}"}
        entry = pool[slot - 1]
        if isinstance(entry, dict) and entry:
            evicted.append({"slot": slot, "path": entry["path"]})
            pool[slot - 1] = None
        else:
            free.append(slot)
    if evicted:
        save_pool(ctx.store, ctx.job.id, pool)
    return {"ok": True, "evicted": evicted,
            "already_free": free,
            "pool": pool_summary(pool),
            "note": "evicted images keep their [image: ...] marker in history "
                    "but are no longer sent as pixels; re-read with read_image "
                    "to look at one again"}
