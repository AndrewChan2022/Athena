"""Compare finished frames to spatial PNGs along the same tracked smoke motion."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from production.candle_delivery import compare_ridges, decode, native_profiles, png, probe
from production.candle_finish import FIRST_SMOKE, LUMA, REGION, Smoke, smooth, track


def read_frame(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint16:
        raise ValueError(f"Expected 16-bit RGB at {path}")
    return image


def bands(rgb):
    y = rgb @ LUMA
    return smooth(y, 1.) - smooth(y, 3.)


def measure_aligned(source, finished, ffmpeg, video):
    previous = None
    reference = []
    reconstructed = []
    raw = []
    sums = {}
    count = 0
    pairs = []
    for i, frame in enumerate(decode(video, ffmpeg, high_depth=True)):
        name = f"candle-{i:03}.png"
        spatial = cv2.imread(str(source / name))
        full = read_frame(finished / "rgb16" / name)
        display = cv2.imread(str(finished / "rgb8" / name))
        for image, original in [(full, spatial.astype(np.uint16) * 257), (display, spatial)]:
            changes = image != original
            if i >= FIRST_SMOKE:
                changes[REGION] = False
            if changes.any():
                raise ValueError(f"Changed a protected pixel in {name}")
        if i < 48:
            continue
        if i < 80:
            reference.append(native_profiles(spatial[..., ::-1]))
            reconstructed.append(native_profiles(frame))
            raw.append(native_profiles(png(source / "unfiltered", i)))
        center = Smoke(spatial[REGION])
        current = {
            "source": bands(center.image),
            "rgb16": bands(full[REGION].astype(np.float32) / 257.),
            "rgb8": bands(display[REGION].astype(np.float32)),
            "main10": bands(frame[REGION][..., ::-1]),
        }
        if previous is not None:
            coords, valid = track(before, center)
            if not valid.any():
                raise ValueError(f"No reliable motion at {name}")
            count += int(valid.sum())
            values = {}
            for label, band in current.items():
                aligned = cv2.remap(previous[label], coords, None, cv2.INTER_LINEAR)
                squared = (band[valid] - aligned[valid]) ** 2
                sums[label] = sums.get(label, 0.) + float(np.sum(squared, dtype=np.float64))
                values[label] = float(np.sqrt(squared.mean()))
            pairs.append(values)
        before = center
        previous = current
    rows = np.concatenate(reconstructed)
    return {
        "samples": count,
        "protected_pixels_verified": True,
        "spatial_to_main10": compare_ridges(np.concatenate(reference), rows),
        "raw_to_main10": compare_ridges(np.concatenate(raw), rows),
        "aligned_rms": {k: (v / count) ** 0.5 for k, v in sums.items()},
        "improved_pairs": {
            k: sum(pair[k] < pair["source"] for pair in pairs) for k in sums if k != "source"
        },
        "pairs_48_to_95": pairs,
    }


def check(result):
    folds = result["spatial_to_main10"]
    if folds["retained_at_original_positions"] != folds["reference_strips"]:
        raise ValueError("Lost an original smoke fold")
    if result["aligned_rms"]["main10"] >= result["aligned_rms"]["source"]:
        raise ValueError("No reduction in motion-aligned variation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("finished", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(3)
    if probe(args.video, args.ffprobe)["pix_fmt"] != "yuv420p10le":
        raise ValueError("Expected a 10-bit 4:2:0 delivery")
    result = measure_aligned(args.source, args.finished, args.ffmpeg, args.video)
    args.output.write_text(json.dumps(result, indent=4, allow_nan=False) + "\n", encoding="utf-8")
    if args.check:
        check(result)
