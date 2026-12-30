"""Measure consecutive 8-bit luminance changes in fixed 1080p oak shot regions."""

import argparse
import math
from pathlib import Path
import subprocess


REGIONS = {
    "cup": (104, 171, 320, 244),
    "egg": (1555, 384, 208, 160),
    "wood": (600, 826, 550, 181),
}


def measure(executable, source, region, first, end, threshold, step=1):
    x, y, width, height = region
    if source.is_dir():
        inputs = ["-start_number", str(first), "-i", str(source / "splash-%03d.png")]
        select = ""
    else:
        inputs = ["-i", str(source)]
        select = f"trim=start_frame={first}:end_frame={end},"

    filters = f"{select}format=gray,crop={width}:{height}:{x}:{y}:exact=1"
    result = subprocess.run([
        executable, "-nostdin", "-loglevel", "error", "-xerror", *inputs,
        "-vf", filters, "-frames:v", str(end - first), "-pix_fmt", "gray",
        "-f", "rawvideo", "pipe:1",
    ], stdout=subprocess.PIPE, check=True)
    data = result.stdout
    stride = width * height
    if len(data) != stride * (end - first):
        raise ValueError(f"Missing frames or invalid crop for {source}")
    if step > 1:
        data = b"".join(
            data[i:i + stride] for i in range(0, len(data), stride * step)
        )
    total = 0
    second = 0
    jumps = 0
    peak = 0
    for i in range(stride, len(data)):
        delta = abs(data[i] - data[i - stride])
        total += delta * delta
        if i >= 2 * stride:
            change = data[i] - 2 * data[i - stride] + data[i - 2 * stride]
            second += change * change
        if delta > threshold:
            jumps += 1
        peak = max(peak, delta)
    rms2 = math.nan
    if len(data) > 2 * stride:
        rms2 = math.sqrt(second / (len(data) - 2 * stride))
    return math.sqrt(total / (len(data) - stride)), jumps, peak, rms2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+", help="PNG folder or video file")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--first", type=int, default=16)
    parser.add_argument("--end", type=int, default=21, help="Exclusive end")
    parser.add_argument("--stride", type=int, default=1, help="Interval in source frames")
    parser.add_argument("--threshold", type=int, default=20)
    parser.add_argument(
        "--grain", action="store_true",
        help="Measure wood below the crown and farther into the foreground",
    )
    args = parser.parse_args()
    if args.stride < 1 or args.first < 0 or args.end <= args.first + args.stride:
        parser.error("At least two frames are required")
    regions = REGIONS
    if args.grain:
        regions = {
            "grain": (720, 765, 480, 70),
            "foreground": (720, 825, 480, 30),
        }
    for source in args.sources:
        for name, region in regions.items():
            rms, jumps, peak, rms2 = measure(
                args.ffmpeg, source, region, args.first, args.end, args.threshold, args.stride
            )
            print(f"{source} {name} RMS {rms:.3f} jumps {jumps} peak {peak} second_RMS {rms2:.3f}")


if __name__ == "__main__":
    main()
