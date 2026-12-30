"""Measure the encoded tea light and, optionally, the original camera event."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np


def decode(file, ffmpeg, photographed=False):
    filters = ["scale=768:432", "format=rgb24"]
    if photographed:
        filters.insert(0, r"select=between(n\,360\,480)")
    expected = 121 if photographed else 96
    args = [
        ffmpeg, "-v", "error", "-nostdin", "-i", str(file), "-an",
        "-vf", ",".join(filters), "-fps_mode", "passthrough",
        "-frames:v", str(expected if photographed else expected + 1),
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-"
    ]
    data = subprocess.run(args, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(data, dtype=np.uint8).reshape(expected, 432, 768, 3)


def measure(frames, start, fps):
    # Exclude the wax, glowing wick, bokeh and reflected flame from the crop.
    bright = frames[:, 75:233, 360:445].max(axis=3) > 165
    area = bright.sum(axis=(1, 2))
    dark = np.flatnonzero(area < 85)
    if not len(dark) or dark[0] == 0:
        raise ValueError("No lit-to-dark transition in the measurement window")
    event = int(dark[0])
    gaps = []
    for i, mask in enumerate(bright[:event]):
        rows = np.flatnonzero(mask.sum(axis=1) >= 2)
        if np.any(np.diff(rows) > 2):
            gaps.append(start + i)
    return {
        "first_dark_frame": start + event,
        "extinction_seconds": round((start + event) / fps, 4),
        "frames_with_vertical_gaps": gaps,
        "bright_frames_after_extinction": int(np.count_nonzero(area[event:] >= 85)),
        "transition_area_px": area[max(0, event - 4):event + 1].tolist(),
    }


def compare(frames, reference):
    # Match by timestamp. Fixed windows are defined on the 768 x 432 camera
    # raster. Keep the last 28 frames for the plume, including faint smoke.
    indices = np.rint(np.arange(96) * (30000 / 1001) / 24).astype(int)
    windows = {
        "whole": (0, 0, 0, 768, 432),
        "aluminum": (0, 298, 286, 491, 338),
        "reflection": (0, 283, 371, 564, 432),
        "smoke": (68, 95, 105, 410, 246),
    }
    totals = dict.fromkeys(windows, 0)
    for i, j in enumerate(indices):
        error = np.abs(frames[i].astype(np.int16) - reference[j])
        for name, (start, x, y, right, bottom) in windows.items():
            if i >= start:
                totals[name] += float(error[y:bottom, x:right].mean())
    return {
        name: round(total / (len(frames) - windows[name][0]), 3)
        for name, total in totals.items()
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("movie", type=Path)
    cli.add_argument("--camera", type=Path, help="Original normal-speed WebM")
    cli.add_argument("--baseline", type=Path, help="Previous 96-frame MP4 for comparison")
    cli.add_argument("--ffmpeg", default="ffmpeg")
    args = cli.parse_args()
    if args.baseline and not args.camera:
        cli.error("--baseline requires --camera")
    frames = decode(args.movie, args.ffmpeg)
    render = measure(frames, 0, 24)
    # The background patch is away from the smoke and moving highlights.
    patch = frames[:, 20:104, 65:213]
    render["background_std_8bit"] = round(float(patch.std(axis=0).mean()), 3)
    result = {"render": render}
    if args.camera:
        reference = decode(args.camera, args.ffmpeg, photographed=True)
        # Frame 360 defines t=0 for the comparison. Show camera frame numbers
        # relative to this origin so both event times use the same clock.
        result["camera"] = measure(reference[70:91], 70, 30000 / 1001)
        result["mean_absolute_rgb_8bit"] = compare(frames, reference)
        if args.baseline:
            baseline = decode(args.baseline, args.ffmpeg)
            result["baseline_mean_absolute_rgb_8bit"] = compare(baseline, reference)
    print(json.dumps(result, indent=4))
    if render["bright_frames_after_extinction"] or not 65 <= render["first_dark_frame"] <= 69:
        raise SystemExit("Check the extinction timing and possible re-ignition")


if __name__ == "__main__":
    main()
