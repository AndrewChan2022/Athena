"""Measure the fixed-camera coupled-flame study and optional reference stills."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def read(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32)


def luminous(rgb):
    red, green, blue = np.moveaxis(rgb, -1, 0)
    # Include the clipped white core in photographs.
    return (red > 165) & (green > 66) & ((red - blue > 70) | (green > 190))


def aspect(mask):
    widths = mask.sum(axis=1)
    if not widths.any():
        raise ValueError("No warm flame found")
    return float(np.count_nonzero(widths) / widths.max())


def smoke_width(patch):
    """Effective horizontal width per scanline, invariant to a common gain."""
    value = patch.mean(axis=2)
    signal = np.maximum(value - np.median(value, axis=1, keepdims=True), 0)
    peak = signal.max(axis=1)
    valid = peak > 8
    if not valid.any():
        raise ValueError("Smoke is below the detection threshold")
    return float(np.median(signal.sum(axis=1)[valid] / peak[valid]))


def photograph(flame, smoke):
    # These crops correspond to the two cited 500-pixel Commons previews.
    if flame.shape != (894, 500, 3) or smoke.shape != (375, 500, 3):
        raise ValueError("Use the reference previews at their documented size")
    return {
        "flame_aspect": aspect(luminous(flame[:490])),
        "smoke_expansion": smoke_width(smoke[128:152, 120:400])
        / smoke_width(smoke[222:246, 120:400]),
    }


def detail(luma):
    center = luma[1:-1, 1:-1]
    return center - 0.25 * (
        luma[1:-1, 2:] + luma[1:-1, :-2] + luma[2:, 1:-1] + luma[:-2, 1:-1]
    )


def temporal_detail(plume):
    # Select the interior of the moving plume in BOTH frames. This
    # diagnostic includes advected detail and cannot isolate Monte Carlo noise.
    high = np.stack([detail(p) for p in plume])
    bright = plume[:, 1:-1, 1:-1] > 15
    selected = bright[1:] & bright[:-1]
    if not selected.any():
        raise ValueError("Missing residual plume")
    delta = np.diff(high, axis=0)[selected]
    return {
        "post_gust_spatial_detail_rms": float(np.sqrt(np.mean(high[bright] ** 2))),
        "post_gust_plume_detail_rms": float(np.sqrt(np.mean(delta ** 2))),
        "post_gust_plume_p95": float(np.percentile(np.abs(delta), 95)),
    }


def measure_plume(directory):
    """Compare raw frame sequences even when only the post-gust shot exists."""
    plume = []
    previous = None
    for i in range(48, 96):
        path = directory / f"candle-{i:03}.png"
        rgb = read(path)
        if rgb.shape != (432, 768, 3) or not rgb.any() or np.array_equal(rgb, previous):
            raise ValueError(f"Invalid or repeated plume frame at {path}")
        previous = rgb
        luma = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        plume.append(luma[15:275, 215:645])
    return temporal_detail(np.stack(plume))


def measure(directory):
    frames = sorted(directory.glob("candle-*.png"))
    if [p.name for p in frames] != [f"candle-{i:03}.png" for i in range(96)]:
        raise ValueError("Expected 96 consecutive frames at 24 fps")

    areas = []
    gaps = []
    plume = []
    wall = []
    flame_aspect = None
    expansion = None
    widths = []
    previous = None
    for i, path in enumerate(frames):
        rgb = read(path)
        if rgb.shape != (432, 768, 3):
            raise ValueError(f"Expected 768 x 432 at {path}")
        if not rgb.any() or np.array_equal(rgb, previous):
            raise ValueError(f"Blank or repeated frame at {path}")
        previous = rgb
        # The curved tip sits at x=391 and y=290 in this fixed camera.
        mask = luminous(rgb[:290])
        areas.append(int(mask.sum()))
        if i == 32:
            flame_aspect = aspect(mask)
        if mask.sum() >= 100:
            y, x = np.where(mask)
            nearest = np.hypot(y - 290, x - 391).min()
            gaps.append((i, float(nearest)))
        # Keep the original diagnostic and measure a fixed window spanning
        # the passage of the large bend. Do not discard faint frames.
        if 48 <= i < 80:
            upper = smoke_width(rgb[130:160, 190:590])
            lower = smoke_width(rgb[248:278, 190:590])
            widths.append((upper, lower, upper / lower))
            if i == 57:
                expansion = upper / lower
        luma = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        if i >= 48:
            plume.append(luma[15:275, 215:645])
            wall.append(luma[385:416, 275:365])

    active = [i for i, value in enumerate(areas) if value >= 100]
    if not active or active[-1] < 32 or active[-1] == 95:
        raise ValueError("Expected both a lit candle and extinction")
    plume = np.stack(plume)
    median_upper, median_lower, median_ratio = np.median(widths, axis=0)
    return {
        "median_upper_width_px_48_to_79": float(median_upper),
        "median_lower_width_px_48_to_79": float(median_lower),
        "median_expansion_48_to_79": float(median_ratio),
        "frame32_flame_aspect": flame_aspect,
        "frame57_smoke_expansion": expansion,
        "last_lit_frame": active[-1],
        "detached_frames": [i for i, gap in gaps if i >= 32 and gap > 8],
        "peak_gap_px": max(gap for i, gap in gaps if i >= 32),
        "lit_pixels_34_to_43": areas[34:44],
        **temporal_detail(plume),
        "post_gust_wall_second_difference_rms": float(np.sqrt(np.mean(np.diff(wall, n=2, axis=0) ** 2))),
        "plume_peak_luma_by_half_second": [
            float(np.mean(window.max(axis=(1, 2)))) for window in np.split(plume, 4)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--photos", nargs=2, type=Path, metavar=("FLAME", "SMOKE"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plume-only", action="store_true", help="Measure frames 48 through 95 only")
    args = parser.parse_args()
    analyze = measure_plume if args.plume_only else measure
    report = {"current": analyze(args.current)}
    if args.previous:
        report["previous"] = analyze(args.previous)
    if args.photos:
        report["photos"] = photograph(*map(read, args.photos))
    result = json.dumps(report, indent=4, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
