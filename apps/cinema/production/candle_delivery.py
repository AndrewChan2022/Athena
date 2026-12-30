"""Audit native 1080p Prism candle frames and an encoded four-second delivery."""
import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from validation.candle_folds import profiles, ridge_pair
from validation.candle_stability import luminous, measure_plume, smoke_width, temporal_detail


HEIGHT = 1080
WIDTH = 1920
COUNT = 96
FPS = 24
SCALE = WIDTH / 768
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def probe(path, ffprobe):
    command = [
        ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,width,height,pix_fmt,avg_frame_rate,duration:"
        "frame=best_effort_timestamp_time", "-of", "json", str(path),
    ]
    data = json.loads(subprocess.check_output(command))
    stream = data["streams"][0]
    times = [float(frame["best_effort_timestamp_time"]) for frame in data["frames"]]
    if (stream["width"], stream["height"]) != (WIDTH, HEIGHT):
        raise ValueError("Expected a native 1920 x 1080 stream")
    if Fraction(stream["avg_frame_rate"]) != FPS or len(times) != COUNT:
        raise ValueError("Expected 96 frames at 24 fps")
    if not np.allclose(times, np.arange(COUNT) / FPS, rtol=0, atol=1e-6):
        raise ValueError("Missing or uneven presentation timestamps")
    if abs(float(stream["duration"]) - COUNT / FPS) > 1e-6:
        raise ValueError("Unexpected presentation duration")
    return {**stream, "frames": len(times), "cadence_verified": True}


def decode(path, ffmpeg, high_depth=False):
    """Keep sub-code-value precision when measuring high bit depth streams."""
    format_name = "rgb48le" if high_depth else "rgb24"
    dtype = np.dtype("<u2" if high_depth else "u1")
    command = [
        ffmpeg, "-v", "error", "-xerror", "-nostdin", "-i", str(path),
        # probe() verifies every timestamp and the exact CFR input cadence.
        "-an", "-f", "rawvideo", "-pix_fmt", format_name, "-",
    ]
    size = WIDTH * HEIGHT * 3 * dtype.itemsize
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        for i in range(COUNT):
            data = process.stdout.read(size)
            if len(data) != size:
                raise ValueError(f"Incomplete video frame {i}")
            rgb = np.frombuffer(data, dtype).reshape(HEIGHT, WIDTH, 3)
            if high_depth:
                yield rgb.astype(np.float32) / 257.
            else:
                yield rgb
        if process.stdout.read(1) or process.wait() != 0:
            raise ValueError("Unexpected video length or decoder error")


def png(directory, index):
    path = directory / f"candle-{index:03}.png"
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def native_profiles(image):
    # Same field of view and 36 strips as the 432p diagnostic. Compute
    # brightness and peak locations directly on the native pixel grid.
    y = image[40:400, 500:1475] @ LUMA
    blurred = cv2.GaussianBlur(y, (0, 0), 2.5 * SCALE)
    return blurred.reshape(36, 10, 975).mean(axis=1)


def contrast(row, positions):
    first, valley, second = np.interp(positions, np.arange(len(row)), row)
    peak = min(first, second)
    return float(1 - valley / peak) if peak > 0 else 0.


def compare_ridges(before, after):
    # Match centers of pixels in the same camera, without moving the
    # measurement to a different pair if an old valley disappears.
    result = []
    for a, b in zip(before, after, strict=True):
        scale = len(b) / len(a)
        pair = ridge_pair(a, minimum_gap=round(10 * len(a) / 390))
        if pair is not None:
            positions = (np.array(pair) + 0.5) * scale - 0.5
            result.append((contrast(a, pair), contrast(b, positions)))
    if not result:
        raise ValueError("No reference folds to compare")
    return {
        "reference_strips": len(result),
        "retained_at_original_positions": sum(v > 0.2 for _, v in result),
        "reference_mean_contrast": float(np.mean([u for u, _ in result])),
        "current_mean_contrast": float(np.mean([v for _, v in result])),
    }


def summarize_folds(rows):
    counts = [
        sum(ridge_pair(row, minimum_gap=25) is not None for row in frame)
        for frame in rows
    ]
    return {
        "split_strips": sum(counts),
        "frames_with_four_or_more_split_strips": sum(value >= 4 for value in counts),
        "split_strips_48_to_79": counts,
    }


def measure(frames, master=None):
    previous = None
    plume = []
    matched = []
    folds = []
    widths = []
    lit = []
    brightness = []
    exact = 0
    for i, rgb in enumerate(frames):
        if rgb.shape != (HEIGHT, WIDTH, 3) or not rgb.any() or np.array_equal(previous, rgb):
            raise ValueError(f"Invalid or repeated frame {i}")
        if master is not None:
            exact += int(np.array_equal(png(master, i), rgb))
        previous = rgb
        if luminous(rgb[:725].astype(np.float32)).sum() >= 100 * SCALE ** 2:
            lit.append(i)
        if i >= 48:
            # Reference bounds (215,15)..(645,275) rounded to full pixels.
            patch = rgb[38:688, 538:1613] @ LUMA
            plume.append(patch)
            # A separate measurement at the previous camera resolution.
            # Keep native detail, fold detection and delivered pixels untouched.
            reduced = cv2.resize(rgb, (768, 432), interpolation=cv2.INTER_AREA)
            if rgb.dtype != np.uint8:
                reduced = np.rint(reduced)
            matched.append(reduced[15:275, 215:645] @ LUMA)
            brightness.append(float(patch.mean()))
            if i < 80:
                folds.append(native_profiles(rgb))
                widths.append(smoke_width(rgb[325:400, 475:1475]))
    if len(plume) != COUNT - 48 or not lit or lit[-1] == COUNT - 1:
        raise ValueError("Expected a lit flame, extinction and 48 post-gust frames")
    plume = np.stack(plume)
    # Measure the worst consecutive pair as well as the pooled result.
    pairs = [
        temporal_detail(plume[i:i + 2])["post_gust_plume_detail_rms"]
        for i in range(len(plume) - 1)
    ]
    worst = 48 + int(np.argmax(pairs))
    result = {
        "last_lit_frame": lit[-1],
        "post_gust": temporal_detail(plume),
        "matched_432p": temporal_detail(np.stack(matched)),
        "upper": temporal_detail(plume[:, :362]),
        "lower": temporal_detail(plume[:, 362:]),
        "worst_detail_pair": [worst, worst + 1],
        "pair_rms_48_to_95": pairs,
        "median_upper_width_px": float(np.median(widths)),
        "mean_luma_48_to_95": brightness,
        **summarize_folds(folds),
    }
    if master is not None:
        result["identical_to_spatial_pngs"] = exact
    return result, np.concatenate(folds)


def compare_stability(before, after):
    # Differences in crop brightness relative to the source cancel much
    # of the intended movement of smoke into and out of the frame.
    error = np.subtract(after["mean_luma_48_to_95"], before["mean_luma_48_to_95"])
    pairs = np.subtract(after["pair_rms_48_to_95"], before["pair_rms_48_to_95"])
    return {
        "max_mean_luma_error": float(np.abs(error).max()),
        "max_frame_change_error": float(np.abs(np.diff(error)).max()),
        "pairs_with_lower_detail_rms": int(np.count_nonzero(pairs < 0)),
    }


def analyze(options):
    cv2.setNumThreads(2)
    report = {}
    root = options.frames
    for name, directory in [("raw", root / "unfiltered"), ("spatial", root)]:
        images = (png(directory, i) for i in range(COUNT))
        metrics, rows = measure(images)
        report[name] = metrics
        if name == "raw":
            raw = rows
        else:
            filtered = rows
    report["raw_to_spatial"] = {
        **compare_ridges(raw, filtered),
        **compare_stability(report["raw"], report["spatial"]),
    }
    report["reference_432p"] = measure_plume(options.reference)
    reference = np.concatenate([
        profiles(png(options.reference, i)) for i in range(48, 80)
    ])
    report["reference_to_spatial"] = compare_ridges(reference, filtered)
    for video in options.video:
        stream = probe(video, options.ffprobe)
        high_depth = stream["pix_fmt"].endswith(("10le", "12le", "16le"))
        metrics, rows = measure(decode(video, options.ffmpeg, high_depth), root)
        report[video.name] = {
            "stream": stream,
            **metrics,
            "spatial_to_video": compare_ridges(filtered, rows),
            "reference_to_video": compare_ridges(reference, rows),
            **compare_stability(report["spatial"], metrics),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, help="Native spatial PNGs with unfiltered/ subfolder")
    parser.add_argument("reference", type=Path, help="Earlier 768 x 432 spatial PNGs")
    parser.add_argument("video", type=Path, nargs="+")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = analyze(args)
    args.output.write_text(json.dumps(results, indent=4, allow_nan=False) + "\n", encoding="utf-8")
