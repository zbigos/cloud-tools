#!/usr/bin/env python3
"""A toy ray tracer: a street of buildings, one sun, hard shadows.

Stdlib only. Traces rays against axis-aligned boxes (buildings), spheres
(trees), and a ground plane, shades with Lambert diffuse plus a Blinn
specular highlight, and writes a binary PPM (P6) image.

    python3 raytracer.py [--width 320] [--height 180] [--output street.ppm]

Nothing fancy on purpose: this is the workload for the orchestrator's
first CPU-job experiment, so it should be fast, deterministic, and
easy to check by eye.
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field


# ------------------------------------------------------------------ vectors --

Vec = tuple[float, float, float]


def add(a: Vec, b: Vec) -> Vec:
    """Sum of two vectors."""
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a: Vec, b: Vec) -> Vec:
    """``a - b``, which points from ``b`` to ``a``."""
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def mul(a: Vec, s: float) -> Vec:
    """``a`` scaled by ``s``."""
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a: Vec, b: Vec) -> float:
    """Dot product."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vec, b: Vec) -> Vec:
    """Cross product: a vector at right angles to both."""
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def norm(a: Vec) -> Vec:
    """``a`` scaled to length 1; the zero vector stays zero."""
    n = math.sqrt(dot(a, a))
    return (a[0] / n, a[1] / n, a[2] / n) if n else (0.0, 0.0, 0.0)


def clamp01(x: float) -> float:
    """``x`` limited to 0..1, the range of a colour channel."""
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def clamped(channels: Iterable[float]) -> Vec:
    """Three colour channels, each limited to 0..1."""
    r, g, b = (clamp01(c) for c in channels)
    return (r, g, b)


# ------------------------------------------------------------------ scene --

@dataclass(frozen=True)
class Hit:
    """Where a ray first meets an object, ``t`` along the ray."""

    t: float
    point: Vec
    normal: Vec
    color: Callable[[Vec], Vec]  # shading, may depend on the hit point


@dataclass(frozen=True)
class Sphere:
    """A ball of one colour."""

    center: Vec
    radius: float
    color: Vec

    def intersect(self, origin: Vec, direction: Vec) -> Hit | None:
        """The nearest hit in front of ``origin``, or None."""
        oc = sub(origin, self.center)
        b = dot(oc, direction)
        c = dot(oc, oc) - self.radius * self.radius
        disc = b * b - c
        if disc <= 0.0:
            return None
        t = -b - math.sqrt(disc)
        if t <= 1e-6:
            t = -b + math.sqrt(disc)
            if t <= 1e-6:
                return None
        point = add(origin, mul(direction, t))
        return Hit(t, point, norm(sub(point, self.center)), lambda p: self.color)


@dataclass(frozen=True)
class Box:
    """Axis-aligned box. ``shade`` paints the surface by hit point (windows)."""
    lo: Vec
    hi: Vec
    shade: Callable[[Vec], Vec]

    def intersect(self, origin: Vec, direction: Vec) -> Hit | None:
        """The nearest hit in front of ``origin``, or None."""
        tmin, tmax = -math.inf, math.inf
        normal = (0.0, 0.0, 0.0)
        for axis in range(3):
            if abs(direction[axis]) < 1e-12:
                if not (self.lo[axis] < origin[axis] < self.hi[axis]):
                    return None
                continue
            inv = 1.0 / direction[axis]
            t0, t1 = (self.lo[axis] - origin[axis]) * inv, (self.hi[axis] - origin[axis]) * inv
            if t0 > t1:
                t0, t1 = t1, t0
            n = [0.0, 0.0, 0.0]
            n[axis] = -1.0 if direction[axis] > 0 else 1.0
            normal = (n[0], n[1], n[2])
            if t0 > tmin:
                tmin = t0
            if t1 < tmax:
                tmax = t1
            if tmax < tmin:
                return None
        if tmin <= 1e-6:
            return None
        point = add(origin, mul(direction, tmin))
        return Hit(tmin, point, normal, self.shade)


@dataclass(frozen=True)
class Plane:
    """A horizontal plane at height ``y``, seen from above."""

    y: float
    shade: Callable[[Vec], Vec]

    def intersect(self, origin: Vec, direction: Vec) -> Hit | None:
        """The nearest hit in front of ``origin``, or None."""
        if abs(direction[1]) < 1e-12:
            return None
        t = (self.y - origin[1]) / direction[1]
        if t <= 1e-6:
            return None
        point = add(origin, mul(direction, t))
        return Hit(t, point, (0.0, 1.0, 0.0), self.shade)


@dataclass
class Scene:
    """The objects and the light. Colours are RGB in 0..1."""

    objects: list[Sphere | Box | Plane] = field(default_factory=list)
    sun_dir: Vec = (0.45, 0.75, 0.35)  # direction *toward* the sun
    sky_top: Vec = (0.35, 0.55, 0.85)
    sky_bottom: Vec = (0.85, 0.88, 0.92)
    ambient: float = 0.25
    specular: float = 0.25

    def closest(self, origin: Vec, direction: Vec) -> Hit | None:
        """The nearest hit along the ray, or None for the sky."""
        best: Hit | None = None
        for obj in self.objects:
            hit = obj.intersect(origin, direction)
            if hit is not None and (best is None or hit.t < best.t):
                best = hit
        return best

    def occluded(self, origin: Vec, direction: Vec, max_t: float) -> bool:
        """True if anything blocks the ray before max_t (shadow ray)."""
        for obj in self.objects:
            hit = obj.intersect(origin, direction)
            if hit is not None and hit.t < max_t:
                return True
        return False

    def shade(self, hit: Hit, view_dir: Vec) -> Vec:
        """The colour of a hit: ambient light, plus sun and highlight if it isn't in shadow."""
        base = hit.color(hit.point)
        ndl = max(0.0, dot(hit.normal, self.sun_dir))
        diffuse = self.ambient + (1.0 - self.ambient) * ndl
        if ndl > 0.0 and not self.occluded(
                add(hit.point, mul(hit.normal, 1e-4)), self.sun_dir, 1e6):
            # Blinn-Phong highlight.
            halfway = norm(add(self.sun_dir, mul(view_dir, -1.0)))
            spec = self.specular * max(0.0, dot(hit.normal, halfway)) ** 32
            return clamped(c * diffuse + spec for c in base)
        return clamped(c * self.ambient for c in base)

    def trace(self, origin: Vec, direction: Vec) -> Vec:
        """The colour seen along one ray."""
        hit = self.closest(origin, direction)
        if hit is None:
            t = 0.5 * (direction[1] + 1.0)
            return clamped(b * (1.0 - t) + top * t
                           for b, top in zip(self.sky_bottom, self.sky_top))
        return self.shade(hit, direction)


# ------------------------------------------------------------------ street --

def _windows(base: Vec, lit: Vec) -> Callable[[Vec], Vec]:
    """Building facade: window grid, some windows lit (warm) at night-ish."""

    def shade(p: Vec) -> Vec:
        # p is on a box face; grid in the two dominant axes via |x|,|z|,y.
        u, v = abs(p[0]) % 1.6, p[1] % 1.8
        if 0.25 < u < 1.25 and 0.3 < v < 1.5:
            # Deterministic pseudo-random lit windows, keyed by cell.
            cell = int(abs(p[0]) / 1.6) * 7 + int(p[1] / 1.8) * 3 + int(abs(p[2]) / 1.6)
            return lit if cell % 3 == 0 else (0.08, 0.10, 0.14)
        return base

    return shade


def build_street() -> Scene:
    """The scene all renders use: ground, ten buildings, trees and a water tower."""
    scene = Scene()
    # Ground: asphalt with a lighter sidewalk stripe along z.
    def ground(p: Vec) -> Vec:
        stripe = 0.55 if abs(p[2]) % 6.0 < 1.2 else 0.32
        checker = 0.06 if int(p[0] // 2) % 2 == int(p[2] // 2) % 2 else 0.0
        return (stripe + checker, stripe + checker, stripe + checker + 0.02)

    scene.objects.append(Plane(0.0, ground))

    # Two rows of buildings flanking a street running along z.
    palettes = [
        ((0.72, 0.62, 0.48), (1.0, 0.75, 0.35)),  # sandstone
        ((0.55, 0.58, 0.66), (1.0, 0.80, 0.40)),  # grey-blue
        ((0.62, 0.45, 0.38), (1.0, 0.72, 0.30)),  # brick
    ]
    for side, x0 in (("west", -9.0), ("east", 9.0)):
        for i, z in enumerate((-14.0, -8.0, -2.0, 4.0, 10.0)):
            height = 4.0 + ((i * 2 + (side == "east")) % 3) * 2.5
            depth = 3.0 + (i % 2)
            base, lit = palettes[(i + (side == "east")) % len(palettes)]
            scene.objects.append(Box(
                lo=(x0 - 1.6 if side == "west" else x0, 0.0, z - depth / 2),
                hi=(x0 + 1.6 if side == "west" else x0, height, z + depth / 2),
                shade=_windows(base, lit)))
    # A couple of trees (trunk + foliage sphere).
    for x, z in ((-4.0, -6.0), (4.0, 2.0), (-4.5, 8.0)):
        scene.objects.append(Sphere((x, 1.2, z), 0.12, (0.35, 0.22, 0.12)))
        scene.objects.append(Sphere((x, 2.6, z), 0.9, (0.25, 0.45, 0.20)))
    # A water tower silhouette on the far building.
    scene.objects.append(Sphere((-9.0, 11.5, -11.0), 1.1, (0.45, 0.30, 0.22)))
    return scene


# ------------------------------------------------------------------ render --

def render(scene: Scene, width: int, height: int, *, y_offset: int = 0,
           total_height: int | None = None, on_progress: Callable[[int], None] | None = None) -> bytes:
    """Render ``height`` rows starting at global row ``y_offset``.

    With ``total_height`` set, the camera frustum is computed for the full
    image, so a band stitched under its neighbours lines up exactly.
    ``on_progress`` (if given) is called with a 0-100 completion percent
    roughly every 10% of rows.
    """
    origin = (0.0, 2.2, 16.0)
    look_at = (0.0, 3.0, -10.0)
    fwd = norm(sub(look_at, origin))
    right = norm(cross(fwd, (0.0, 1.0, 0.0)))
    up = cross(right, fwd)
    total = total_height if total_height is not None else height
    aspect = width / total
    fov_scale = 1.2
    pixels = bytearray()
    step = max(1, height // 10)
    for gy in range(y_offset, y_offset + height):
        v = (1.0 - 2.0 * (gy + 0.5) / total) * fov_scale
        for x in range(width):
            u = (2.0 * (x + 0.5) / width - 1.0) * aspect * fov_scale
            direction = norm(add(add(mul(right, u), mul(up, v)), fwd))
            r, g, b = scene.trace(origin, direction)
            pixels += bytes((int(r * 255), int(g * 255), int(b * 255)))
        if on_progress and ((gy - y_offset + 1) % step == 0 or gy == y_offset + height - 1):
            on_progress(round(100 * (gy - y_offset + 1) / height))
    return b"P6\n" + f"{width} {height}\n255\n".encode() + bytes(pixels)


def main(argv: list[str] | None = None) -> int:
    """Render to a file, printing ``PROGRESS n`` lines for the orchestrator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=180)
    parser.add_argument("--output", default="street.ppm")
    parser.add_argument("--y-offset", type=int, default=0,
                        help="First global row to render (for banded, parallel renders).")
    parser.add_argument("--total-height", type=int, default=None,
                        help="Height of the full image (defaults to --height).")
    args = parser.parse_args(argv)
    if args.width <= 0 or args.height <= 0 or args.y_offset < 0:
        parser.error("--width/--height must be positive, --y-offset >= 0")
    start = time.perf_counter()
    data = render(build_street(), args.width, args.height,
                  y_offset=args.y_offset, total_height=args.total_height,
                  on_progress=lambda pct: print(f"PROGRESS {pct}", flush=True))
    elapsed = time.perf_counter() - start
    with open(args.output, "wb") as fh:
        fh.write(data)
    print(f"wrote {args.output} ({args.width}x{args.height}, {elapsed:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
