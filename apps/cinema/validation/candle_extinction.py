"""Compare the 24 fps flame study to Giles Laurent's normal-speed candle clip."""
import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def footage(path, ffmpeg):
    # Keep the timestamps on the native input frames. No frame rate conversion.
    filters = r"select=between(n\,434\,448),scale=768:432,format=rgb24,showinfo"
    result = subprocess.run([
        ffmpeg, "-hide_banner", "-nostdin", "-i", str(path), "-an",
        "-vf", filters, "-fps_mode", "passthrough", "-frames:v", "15", "-pix_fmt", "rgb24",
        "-f", "rawvideo", "-"
    ], check=True, capture_output=True)
    stamps = re.findall(rb"pts_time:\s*([0-9.]+)", result.stderr)
    if len(stamps) != 15 or len(result.stdout) != 15 * 768 * 432 * 3:
        raise ValueError("Expected the 15 consecutive reference frames 434 through 448")
    images = np.frombuffer(result.stdout, dtype=np.uint8).reshape(15, 432, 768, 3)
    return np.array(stamps, dtype=float), images[:, 137:243, 250:510]


def cinema(path):
    data = []
    for index in range(32, 44):
        with Image.open(path / f"candle-{index:03}.png") as image:
            if image.size != (768, 432):
                raise ValueError("Expected the 768 x 432 coupled-flame camera")
            data.append(np.asarray(image.convert("RGB"))[:290, 250:510])
    return np.arange(32, 44) / 24., np.stack(data)


def crossing(times, curve, threshold):
    below = np.flatnonzero(curve <= threshold)
    if not len(below) or below[0] == 0:
        raise ValueError(f"Missing falling crossing at {threshold}")
    end = below[0]
    t = (curve[end - 1] - threshold) / (curve[end - 1] - curve[end])
    return float(times[end - 1] + t * (times[end] - times[end - 1]))


def measure(times, images):
    if not np.all(np.diff(times) > 0) or len(times) != len(images):
        raise ValueError("Expected strictly increasing timestamps")
    r, g, b = np.moveaxis(images.astype(np.float32), -1, 0)
    warm = ((r > 150) & (g > 90)).sum(axis=(1, 2))
    # Reject the cool white backlight on smoke and warm wick emission.
    blue = ((b > 2 * g + 8) & (b > 35) & (b > r + 15)).sum(axis=(1, 2))
    floor = np.median(warm[-3:])
    span = np.median(warm[:3]) - floor
    if span <= 0:
        raise ValueError("No measurable drop in warm area")
    curve = (warm - floor) / span
    high, half, low = [crossing(times, curve, level) for level in (0.90, 0.50, 0.10)]
    return {
        "pts_seconds": times.tolist(),
        "warm_pixels": warm.tolist(),
        "blue_pixels": blue.tolist(),
        "fade_ms": 1000 * (low - high),
        "first_half_ms": 1000 * (half - high),
        "last_half_ms": 1000 * (low - half),
        "ten_percent_seconds": low,
        "blue_after_ten_percent_peak": int(blue[times >= low].max()),
        "blue_after_ten_percent_frames": int(np.count_nonzero(blue[times >= low] >= 5)),
    }


def check(report):
    """Guard this shot against a frame-scale timing shift and lingering blue."""
    current = report["current"]
    reference = report["reference"]
    interval = 1000. * max(np.diff(current["pts_seconds"]).max(),
                           np.diff(reference["pts_seconds"]).max())
    for key in ("fade_ms", "first_half_ms", "last_half_ms"):
        if abs(current[key] - reference[key]) > interval:
            raise ValueError(f"{key} differs by more than one sampled frame")
    if current["blue_after_ten_percent_frames"] > reference["blue_after_ten_percent_frames"]:
        raise ValueError("Extra blue emission after extinction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("footage", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = {
        "reference": measure(*footage(args.footage, args.ffmpeg)),
        "current": measure(*cinema(args.current)),
    }
    if args.previous:
        report["previous"] = measure(*cinema(args.previous))
    result = json.dumps(report, indent=4, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)
    if args.check:
        check(report)


if __name__ == "__main__":
    main()
