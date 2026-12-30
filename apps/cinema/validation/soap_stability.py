"""Compare two 24 fps Prism soap-contact clips with identical masters.

Track the same right-hand window in the control for both clips. Output
levels are decoded RGB, including compression. Requires FFmpeg and NumPy.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np


def decode(ffmpeg, movie, width):
    output = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(movie),
                             "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
                             "-f", "rawvideo", "-"], stdout=subprocess.PIPE, check=True)
    return np.frombuffer(output.stdout, np.uint8).reshape(96, width * 9 // 16, width, 3)


def window(frame, scale):
    # Locate the brightest contiguous cluster on the right of the small
    # film. Restrict the search vertically to exclude the brass tap.
    x0, x1, y0, y1 = [round(scale * n) for n in (533, 748, 160, 260)]
    brightness = frame[y0:y1, x0:x1].mean(axis=2)
    mask = brightness > 155
    columns = np.flatnonzero(mask.sum(axis=0) >= max(3, round(15 * scale)))
    if not len(columns):
        raise ValueError("Right reflected window is missing")
    y, x = np.nonzero(mask)
    valid = (x > columns[-1] - round(22 * scale)) & (x <= columns[-1] + round(3 * scale))
    if valid.sum() < 20 * scale * scale:
        raise ValueError("Too few window pixels for registration")
    return np.array([x0 + x[valid].mean(), y0 + y[valid].mean()])


def detail(clip, position, rect, scale):
    data = []
    x0, y0, x1, y1 = [round(v * scale) for v in rect]
    for frame, (cx, cy) in zip(clip, position):
        patch = frame[cy+y0-1:cy+y1+1, cx+x0-1:cx+x1+1].astype(np.float32)
        if patch.shape[:2] != (y1 - y0 + 2, x1 - x0 + 2):
            raise ValueError("Measurement region outside image")
        mean = (patch[:-2, 1:-1] + patch[2:, 1:-1] + patch[1:-1, :-2] + patch[1:-1, 2:]) * 0.25
        data.append(patch[1:-1, 1:-1] - mean)
    change = np.diff(np.stack(data), axis=0)
    return np.sqrt(np.mean(change ** 2, axis=(1, 2, 3)))


def report(control, candidate):
    scale = control.shape[2] / 768
    centers = np.array([[window(frame, scale) for frame in clip] for clip in (control, candidate)])
    position = np.rint(centers[0]).astype(int)
    alignment = np.linalg.norm(centers[0] - centers[1], axis=1)
    step = np.linalg.norm(np.diff(centers[0], axis=0), axis=1)
    if step.max() > 10 * scale:
        raise ValueError(f"Unreliable tracking at transition {step.argmax()}")
    result = {
        "frames": len(control),
        "maximum_centroid_difference_px": float(alignment.max()),
        "maximum_tracking_step_px": float(step.max()),
        "frame_mean_shift": float(abs(control.mean() - candidate.mean())),
    }
    regions = {
        "outer_echoes": (14, -44, 56, 44),
        "both_panes": (-111, -51, 28, 48),
        "window": (-15, -25, 15, 25),
    }
    for name, rect in regions.items():
        changes = [detail(clip, position, rect, scale) for clip in (control, candidate)]
        stats = {}
        for interval, span in (("all", slice(None)), ("contact_32_46", slice(32, 46))):
            baseline, filtered = [float(np.sqrt(np.mean(values[span] ** 2))) for values in changes]
            stats[interval] = dict(before=baseline, after=filtered, reduction_pct=100 * (1 - filtered / baseline))
        stats["worst_transition_to_frame"] = int(np.argmax(changes[1]) + 1)
        stats["transitions_improved"] = int((changes[1] < changes[0]).sum())
        stats["per_transition_rms"] = np.stack(changes, axis=1).round(4).tolist()
        result[name] = stats
    # The stationary camera keeps the contact line within this rectangle
    # during frames 32 through 46. Use fixed coordinates, without tracking.
    contact = [round(v * scale) for v in (399, 167, 454, 275)]
    x0, y0, x1, y1 = contact
    changes = []
    for clip in (control, candidate):
        block = clip[32:47, y0-1:y1+1, x0-1:x1+1].astype(np.float32)
        hp = block[:, 1:-1, 1:-1] - 0.25 * (
            block[:, :-2, 1:-1] + block[:, 2:, 1:-1] +
            block[:, 1:-1, :-2] + block[:, 1:-1, 2:])
        changes.append(float(np.sqrt(np.mean(np.diff(hp, axis=0) ** 2))))
    result["contact_line_32_46"] = dict(before=changes[0], after=changes[1],
                                        reduction_pct=100 * (1 - changes[1] / changes[0]))
    # Check highlight sharpness separately from the fine-detail residual.
    for tag, clip in (("before", control), ("after", candidate)):
        edge = []
        for frame, (x, y) in zip(clip, position):
            dx, dy = int(23 * scale), int(32 * scale)
            patch = frame[y-dy:y+dy, x-dx:x+dx].mean(axis=2)
            gy, gx = np.gradient(patch)
            edge.append(np.percentile(np.hypot(gx, gy), 97))
        result[tag + "_highlight_gradient"] = float(np.mean(edge))
        strip = clip[:, round(409 * scale):round(428 * scale), round(70 * scale):round(700 * scale)]
        result[tag + "_table_p99"] = float(np.percentile(abs(np.diff(strip.astype(np.int16), axis=0)), 99))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--width", type=int, default=768)
    args = parser.parse_args()
    stats = report(decode(args.ffmpeg, args.control, args.width),
                   decode(args.ffmpeg, args.candidate, args.width))
    args.output.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")
    for name in ("outer_echoes", "both_panes", "window"):
        stats[name].pop("per_transition_rms")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
