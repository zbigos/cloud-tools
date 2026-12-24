Write a ray tracer in Python, use it to render a detailed street scene at high resolution on 16 rented machines, and join the 16 parts into one image.

You are done when the final image exists, you have looked at it and it shows the whole scene without seams, and you have sent your summary as "final": what you built, the timings, and the path of the image.

## Steps
1. Write `raytracer.py` (see "The scene" and "The program"). Report status with "progress_pct" after every step.
2. Test it here with `exec`: a small image such as 320x180, once whole and once as two bands. Check the header, that it is not all black, and that the two bands joined are byte for byte the same as the whole image. Save a PNG and look at it with `read_image`. Fix problems now, because every later step costs money.
3. Time a small render and work out how long one band of the final image takes on a machine with 2 cores. If it is more than about 15 minutes, reduce the settings as described in "If it is too slow". Report the measured times.
4. Render one test image on a rented machine with `spawn_cpu_job`, wait with `job_status`, and check the downloaded file. Continue only when this has worked.
5. Start 16 jobs, one per band. Start them all first, then wait for each with `job_status`. If a band fails, read its error and start that band once more. A job that stays "queued" is waiting for a machine and does not need a second start.
6. Write `stitch.py`, which joins the bands in order and checks that the width and the maximum colour value are the same in all of them. Run it, make a small PNG of the result, and look at it.
7. Send the summary.

## The scene
This is a showpiece, so make it look good:
- box-shaped buildings with rows of windows, some lit from inside and some of reflecting glass, and a brick texture on the walls,
- spheres for trees and a water tower, cylinders for lamp posts,
- a road with lane markings and a crosswalk, pavements and kerbs,
- a sky gradient, a sun and distance fog,
- reflections (at least 2 levels deep) in glass and wet asphalt,
- depth of field, with the street in focus and the background slightly blurred,
- anti-aliasing with at least 2x2 samples per pixel,
- hard shadows, diffuse and specular light, and at least three materials: matte brick, glossy glass, rough asphalt.

## The program
- Python 3 standard library only.
- Output is a binary PPM (P6). A `--png` option made with `struct` and `zlib` lets you look at the result, because `read_image` cannot open PPM files.
- `--width`, `--height`, `--total-height`, `--y-offset` and `--output` render one band: `--height` rows starting at row `--y-offset` of an image that is `--total-height` rows high. Work out every ray, and any random offsets, from the position in the full image, so that the bands fit together exactly.
- It prints `PROGRESS 40` and so on while it works.

## The final image
6400x3600 pixels in 16 bands of 225 rows. The job for the first band:

{"tool": "spawn_cpu_job", "args": {"spec": {"shape": "cpu3c-2", "image": "python:3.12-slim", "command": "python3 raytracer.py --width 6400 --height 225 --total-height 3600 --y-offset 0 --output band0.ppm", "upload": ".", "downloads": [{"remote": "band0.ppm", "local": "band0.ppm"}], "disk_gb": 10, "lifetime": "terminate_when_done"}}}

## If it is too slow
Reduce in this order, and stop as soon as a band fits in 15 minutes:
1. the resolution, to 4800x2700 and then 3200x1800,
2. the samples per pixel, from 2x2 to 1,
3. the number of depth of field samples,
4. the reflections, to 2 levels.

Keep the shadows, the scene and the 16 bands. The smaller heights do not divide evenly by 16, so let band i start at row i * height // 16 and end where the next one starts.
