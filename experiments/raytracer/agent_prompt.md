# Agent task: build a richer ray tracer, render it in 16 parallel slices

You are working in a sealed sandbox: `/workspace` is writable, everything
else is read-only, and you have **no internet**. Use `report_status`
regularly (with `progress_pct`) so the operator can follow along.

## 1. Write a more complex ray tracer than the toy one

Write `raytracer.py` in `/workspace` (stdlib only, Python 3). It should
render a street scene with, at minimum:

- multiple box buildings with procedural window grids (some windows lit),
- spheres for trees and a water tower,
- a ground plane with a road and sidewalks (not just a checkerboard),
- a sky gradient and a sun,
- hard shadows, diffuse + specular lighting, and at least two materials
  (e.g. matte brick and glossy glass),
- a `--y-offset` / `--total-height` band mode: given a band, render only
  those rows of the *full* image, computed from the full-frame camera, so
  bands stitch byte-for-byte.

Output: binary PPM (P6), plus a `--png` mode if you can manage it with
`struct` + `zlib` only.

## 2. Test it locally first

Render a small image (e.g. 320x180) inside the sandbox with `exec`. Check
the file exists, has the right header, and contains non-black pixels.
Fix problems before spending money on pods.

## 3. Test-render on the cheapest box

Spawn one CPU job on `cpu3c-2` (image `python:3.12-slim`, upload `.`,
download the test render). Relative upload/download paths are relative to
your workspace: the runtime uploads your workspace and downloads results
back into it. Wait for it with `job_status` and confirm it succeeded.
Only then go wide.

## 4. Render the full image in 16 parts

Split a high-resolution frame (e.g. 6400x3600) into 16 horizontal bands
of 225 rows. Spawn 16 CPU jobs on `cpu3c-2`, each rendering one band and
downloading `band{i}.ppm`. Submit all 16 first, then poll with
`job_status` until all succeed (retry a failed band once by spawning it
again).

## 5. Stitch and finish

Write `stitch.py` that concatenates the 16 PPM bands in order, verifying
shared width/maxval. Run it with `exec`, confirm the final image exists
and report its size. Then finish with `{"final": ...}` summarising what
you built and the final image path.

CPU job spec skeleton:

```json
{"shape": "cpu3c-2", "image": "python:3.12-slim",
 "command": "python3 raytracer.py --width 6400 --height 225 --total-height 3600 --y-offset 0 --output band0.ppm",
 "upload": ".", "downloads": [{"remote": "band0.ppm", "local": "band0.ppm"}],
 "disk_gb": 10, "lifetime": "terminate_when_done"}
```
