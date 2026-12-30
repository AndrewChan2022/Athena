"""Compare two 8-bit AVC candle exports using the same source motion."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from production.candle_delivery import LUMA, compare_ridges, decode, native_profiles, png, probe
from production.candle_finish import REGION, Smoke, track
from validation.candle_motion_check import bands
from validation.candle_stability import detail


class BrightnessAudit:
    """Compare the same pixels in both encodes, including faint smoke."""

    def __init__(self):
        self.ranges = (("faint", 6., 15.), ("middle", 15., 35.), ("bright", 35., 256.))
        self.sums = np.zeros((len(self.ranges), 3), dtype=np.float64)
        self.last = None
        self.level = None
        self.brightness = np.zeros(2)
        self.structure = np.zeros(2)
        self.faint_count = 0
        self.faint_pairs = []

    def add_faint(self, luma):
        # Average over a fixed footprint on the earlier plume. Smoothing
        # the selector keeps isolated quantization steps off its boundary.
        level = cv2.GaussianBlur(luma[0], (0, 0), 1.5)
        region = (level > 6.) & (level <= 15.)
        self.faint_count += int(region.sum())
        for index, image in enumerate(luma):
            near = cv2.GaussianBlur(image, (0, 0), 2.)
            far = cv2.GaussianBlur(image, (0, 0), 6.)
            self.brightness[index] += image[region].sum(dtype=np.float64)
            self.structure[index] += np.sum((near[region] - far[region]) ** 2, dtype=np.float64)

    def faint_report(self):
        if self.faint_count == 0:
            raise ValueError("No faint smoke for brightness comparison")
        return {
            "pixels": self.faint_count,
            "mean_luma": (self.brightness / self.faint_count).tolist(),
            "band_rms": np.sqrt(self.structure / self.faint_count).tolist(),
            "pairs_improved": sum(b < a for a, b in self.faint_pairs),
            "pair_rms": self.faint_pairs,
        }

    def add(self, images):
        luma = [frame[38:688, 538:1613] @ LUMA for frame in images]
        self.add_faint(luma)
        high = [detail(y) for y in luma]
        # Define both masks from the earlier playback. A brightness change
        # in the candidate cannot move a pixel out of the measurement.
        level = luma[0][1:-1, 1:-1]
        if self.last is not None:
            for totals, (name, low, high_limit) in zip(self.sums, self.ranges):
                valid = (level > low) & (level <= high_limit)
                valid &= (self.level > low) & (self.level <= high_limit)
                count = int(valid.sum())
                if not count:
                    continue
                totals[0] += count
                errors = []
                for index, (now, before) in enumerate(zip(high, self.last)):
                    delta = now[valid] - before[valid]
                    error = np.sum(delta ** 2, dtype=np.float64)
                    totals[index + 1] += error
                    errors.append(float(np.sqrt(error / count)))
                if name == "faint":
                    self.faint_pairs.append(errors)
        self.last = high
        self.level = level

    def report(self):
        result = {}
        for totals, (name, low, high) in zip(self.sums, self.ranges):
            count, before, after = totals
            if count <= 0:
                raise ValueError(f"No shared pixels in {name} range")
            result[name] = {
                "above": low,
                "through": high,
                "samples": int(count),
                "before": float(np.sqrt(before / count)),
                "after": float(np.sqrt(after / count)),
            }
        return result


def measure_motion(source, previous, current, ffmpeg):
    brightness = BrightnessAudit()
    history = None
    reference = []
    raw = []
    profiles = [[], []]
    sums = np.zeros(2)
    samples = 0
    pairs = []
    streams = (decode(previous, ffmpeg), decode(current, ffmpeg))
    for index, images in enumerate(zip(*streams, strict=True)):
        if index < 48:
            continue
        brightness.add(images)
        spatial = png(source, index)
        if index < 80:
            reference.append(native_profiles(spatial))
            raw.append(native_profiles(png(source / "unfiltered", index)))
            for rows, frame in zip(profiles, images):
                rows.append(native_profiles(frame))
        center = Smoke(spatial[REGION][..., ::-1])
        signals = [bands(frame[REGION][..., ::-1]) for frame in images]
        if history is not None:
            coords, valid = track(before, center)
            if not valid.any():
                raise ValueError(f"No reliable tracks at frame {index}")
            samples += int(valid.sum())
            errors = []
            for j, signal in enumerate(signals):
                prior = cv2.remap(history[j], coords, None, cv2.INTER_LINEAR)
                error = (signal[valid] - prior[valid]) ** 2
                sums[j] += error.sum(dtype=np.float64)
                errors.append(float(np.sqrt(error.mean())))
            pairs.append(errors)
        history = signals
        before = center
    old, new = map(np.concatenate, profiles)
    return {
        "brightness_ranges": brightness.report(),
        "faint_smoke": brightness.faint_report(),
        "tracked_pixels": samples,
        "previous_aligned_rms": float(np.sqrt(sums[0] / samples)),
        "current_aligned_rms": float(np.sqrt(sums[1] / samples)),
        "pairs_improved": sum(b < a for a, b in pairs),
        "spatial_to_current": compare_ridges(np.concatenate(reference), new),
        "raw_to_current": compare_ridges(np.concatenate(raw), new),
        "previous_to_current": compare_ridges(old, new),
        "pairs_48_to_95": pairs,
    }


def check(report):
    for key in ("previous_to_current", "spatial_to_current", "raw_to_current"):
        folds = report[key]
        if folds["retained_at_original_positions"] != folds["reference_strips"]:
            raise ValueError(f"Lost separation at an original fold in {key}")
    if report["current_aligned_rms"] >= report["previous_aligned_rms"]:
        raise ValueError("Motion-aligned variation did not improve")
    for name, values in report.get("brightness_ranges", {}).items():
        if values["after"] >= values["before"]:
            raise ValueError(f"No temporal improvement for {name} pixels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(3)
    for path in (args.previous, args.current):
        stream = probe(path, args.ffprobe)
        if stream["codec_name"] != "h264" or stream["pix_fmt"] not in ("yuv420p", "yuvj420p"):
            raise ValueError("Expected 8-bit 4:2:0 H.264 playback video")
    result = measure_motion(args.source, args.previous, args.current, args.ffmpeg)
    args.output.write_text(json.dumps(result, indent=4, allow_nan=False) + "\n", encoding="utf-8")
    if args.check:
        check(result)
