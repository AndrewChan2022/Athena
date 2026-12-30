"""Compare matched Candle PNGs with and without spatial reconstruction."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from validation.candle_stability import measure_plume, read


def profiles(image):
    gray = image[16:160, 200:590] @ np.array([0.2126, 0.7152, 0.0722])
    # Smooth only for peak detection. The detail metrics use original pixels.
    return cv2.GaussianBlur(gray, (0, 0), 2.5).reshape(36, 4, 390).mean(axis=1)


def ridge_pair(row, minimum_gap=10):
    """Locate the strongest qualifying pair and its intervening valley."""
    high = row[1:-1]
    peaks = np.flatnonzero((high > row[:-2]) & (high >= row[2:]) & (high > 15)) + 1
    best = None
    strongest = 0.2
    for i, left in enumerate(peaks):
        for right in peaks[i + 1:]:
            if right - left < minimum_gap:
                continue
            valley = left + np.argmin(row[left:right])
            peak = min(row[left], row[right])
            contrast = (peak - row[valley]) / peak
            if contrast > strongest:
                best = left, valley, right
                strongest = contrast
    return best


def split_strips(image):
    """Count upper-plume strips with two bright ridges and a clear valley."""
    return sum(ridge_pair(row) is not None for row in profiles(image))


def matched_contrast(previous, current):
    """Measure the new dip at the same three positions as each earlier fold."""
    values = []
    for before, after in zip(profiles(previous), profiles(current)):
        pair = ridge_pair(before)
        if pair is None:
            continue
        left, valley, right = pair
        contrast = []
        for row in (before, after):
            peak = min(row[left], row[right])
            contrast.append(float((peak - row[valley]) / peak) if peak > 0 else 0.)
        values.append(contrast)
    return values


def compare_folds(current, previous):
    dips = []
    for i in range(48, 80):
        name = f"candle-{i:03}.png"
        dips.extend(matched_contrast(read(previous / name), read(current / name)))
    if not dips:
        raise ValueError("No earlier upper folds to compare")
    return {
        "reference_strips": len(dips),
        "retained_at_original_positions": sum(after > 0.2 for _, after in dips),
        "previous_mean_contrast": float(np.mean([before for before, _ in dips])),
        "current_mean_contrast": float(np.mean([after for _, after in dips])),
    }


def summarize(directory):
    metrics = measure_plume(directory)
    counts = [split_strips(read(directory / f"candle-{i:03}.png")) for i in range(48, 80)]
    metrics["split_strips_48_to_79"] = counts
    metrics["frames_with_four_or_more_split_strips"] = sum(n >= 4 for n in counts)
    return metrics


def compare(current, previous):
    result = {}
    for name, root in (("current", current), ("previous", previous)):
        result[name] = {
            "beauty": summarize(root / "unfiltered"),
            "spatial_only": summarize(root),
        }
    return result


def check_improvement(comparison, output):
    """Require lower detail RMS without sacrificing visible upper folds."""
    current = comparison["current"][output]
    previous = comparison["previous"][output]
    for name in ("post_gust_spatial_detail_rms", "post_gust_plume_detail_rms"):
        if not current[name] < previous[name]:
            raise ValueError(f"{output} {name} did not decrease")
    folds = "frames_with_four_or_more_split_strips"
    if current[folds] < max(1, previous[folds]):
        raise ValueError(f"Fewer {output} frames with distinct upper folds")


def check_raw(comparison):
    check_improvement(comparison, "beauty")


def check_spatial(comparison):
    check_improvement(comparison, "spatial_only")
    strips = "split_strips_48_to_79"
    before = comparison["previous"]["spatial_only"][strips]
    after = comparison["current"]["spatial_only"][strips]
    if sum(after) < sum(before):
        raise ValueError("Fewer spatially reconstructed strips with separated ridges")
    matched = comparison["matched_folds"]
    if matched["retained_at_original_positions"] < matched["reference_strips"]:
        raise ValueError("Lost separation at earlier ridge positions")


def verify_inputs(current, previous):
    """Compare decoded pixels so compression and PNG metadata are irrelevant."""
    for i in range(48, 96):
        path = Path("unfiltered") / f"candle-{i:03}.png"
        if not np.array_equal(read(current / path), read(previous / path)):
            raise ValueError(f"Raw inputs differ at frame {i}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("--output", type=Path)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check", action="store_true", help="Require lower raw RMS and retain folds")
    checks.add_argument("--check-spatial", action="store_true",
                        help="Require identical raw PNGs, lower filtered RMS and retained folds")
    args = parser.parse_args()
    comparison = compare(args.current, args.previous)
    if args.check_spatial:
        verify_inputs(args.current, args.previous)
        comparison["matched_folds"] = compare_folds(args.current, args.previous)
    report = json.dumps(comparison, indent=4, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)
    if args.check:
        check_raw(comparison)
    if args.check_spatial:
        check_spatial(comparison)
