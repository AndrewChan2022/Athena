"""Native comparison, range checks and flat-region motion diagnostics for the 38D edit."""
import json
import shutil

import numpy as np
from PIL import Image, ImageDraw

from production.cinematic import COUNT, SHOTS, inventory
from validation.cinematic_review import (RGB, SAMPLES, appearance, compare_levels, extinction, frames,
                              load_font, reference_study, sheet)
from production.jobs import digest, publish


def blocks(image):
    height, width = image.shape
    return image.reshape(height // 8, 8, width // 8, 8).transpose(0, 2, 1, 3)


class Stability:
    """Compare adjacent source and playback frames on the very same quiet 8x8 tiles."""

    def __init__(self):
        self.previous = None
        self.results = {}

    def observe(self, name, index, source, encoded):
        # Exclude fades, crushed shadows, moving edges and large lighting changes.
        # This is a screen-space indicator. It cannot test moving specular highlights.
        if index == 0:
            self.previous = None
            self.results[name] = []
        if (name == "impact" and index < 10) or (name == "dawn" and index > 80):
            return
        raw = blocks(source.astype(np.float32, copy=False))
        display = blocks(encoded.astype(np.float32))
        mean = raw.mean(axis=(2, 3))
        quiet = (mean > 8.) & (mean < 247.) & (np.ptp(raw, axis=(2, 3)) <= 12.)
        if self.previous is not None:
            last_mean, last_quiet, last_raw, last_display = self.previous
            mask = quiet & last_quiet & (np.abs(mean - last_mean) <= 1.)
            if mask.any():
                raw_delta = raw[mask] - last_raw[mask]
                display_delta = display[mask] - last_display[mask]
                self.results[name].append(dict(frame=index, coverage=float(mask.mean()),
                                               source=float(np.abs(raw_delta).mean()),
                                               delivery=float(np.abs(display_delta).mean()),
                                               change_error=float(np.abs(display_delta - raw_delta).mean())))
        self.previous = mean, quiet, raw, display


def read_frame(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected still at {path}")
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (1920, 1080):
            raise ValueError(f"Invalid native frame at {path}")
        return np.asarray(image)


def shell_detail(before, after, path):
    """Measure a patch inside the lit shell at Dawn frame 39, away from the moving rim."""
    stats = {}
    crop = Image.new("RGB", (900, 384))
    for x, (label, image) in enumerate((("phase38c", before), ("phase38d", after))):
        luma = image @ RGB
        interior = luma[400:434, 1160:1240]
        differences = np.diff(interior, n=2, axis=1)
        stats[label] = dict(peak_luma=float(luma.max()), mean_inside=float(interior.mean()),
                            detail_rms=float(np.sqrt(np.mean(differences ** 2) / 6.)))
        crop.paste(Image.fromarray(image[174:558, 1050:1500]), (450 * x, 0))
    crop.save(path)
    return stats


def landmarks(args, movie, sources):
    previous = args.assets / "phase38c"
    control = json.loads((previous / "validation.json").read_text("utf8"))
    result = {}
    for chapter, item in enumerate(sources):
        if item["source"] != "render":
            continue
        name = item["shot"]
        folder = args.work / name
        if inventory(folder, name) != item["png"]:
            raise ValueError(f"Changed source frames for {name}")
        earlier = control["sources"][name]["native"]
        indices = SAMPLES[name]
        delivered = frames(args, movie, [chapter * COUNT + i for i in indices], 1920, 1080)
        baseline = []
        developed = []
        differences = []
        for index, pixels in zip(indices, delivered, strict=True):
            path = folder / f"{name}-{index:03}.png"
            before = read_frame(previous / path.name, earlier[path.name])
            image = read_frame(path, item["png"][index])
            baseline.append(before)
            developed.append(image)
            error = np.abs(image.astype(np.float32) - pixels)
            differences.append(dict(frame=index, rgb_mae=float(error.mean()),
                                    rgb_p99=float(np.percentile(error, 99))))
            shutil.copyfile(path, args.output / path.name)
        if max(row["rgb_mae"] for row in differences) > 5.:
            raise ValueError(f"Check RGB delivery in {name}")
        result[name] = dict(phase38c=appearance(np.stack(baseline)), linear_developed=appearance(np.stack(developed)),
                            playback=appearance(delivered), errors=differences, baseline=earlier)
        if name == "dawn":
            middle = indices.index(39)
            result[name]["shell"] = shell_detail(baseline[middle], developed[middle], args.output / "shell.png")
    return result


def detail_sheet(args, movie, target):
    """Show the same field of view at one output pixel per production pixel."""
    control = args.assets / "phase38c"
    preview = control / "Morning-38C.mp4"
    if digest(preview) != json.loads((control / "validation.json").read_text("utf8"))["video"]:
        raise ValueError("Changed 38C preview")
    crops = {"impact": (73, 628, 352), "hammer": (33, 432, 368),
             "pencils": (39, 644, 238), "dawn": (39, 534, 304)}
    indices = [i * COUNT + crops[shot.name][0] for i, shot in enumerate(SHOTS) if shot.name in crops]
    old = frames(args, preview, indices, 960, 540)
    new = frames(args, movie, indices, 1920, 1080)
    canvas = Image.new("RGB", (1352, 1748), "#101316")
    pen = ImageDraw.Draw(canvas)
    for x, title in ((24, "38C    /    540p preview, enlarged 2×"), (688, "38D    /    1080p delivery, native scale")):
        pen.text((x, 20), title, font=load_font(24, True), fill="#f5f1e9")
    for row, (name, (number, x, y)) in enumerate(crops.items()):
        top = 68 + row * 418
        pen.text((24, top), f"{name.title()}     /     f{number:03}", font=load_font(19), fill="#d4ac73")
        low = old[row, y // 2:y // 2 + 180, x // 2:x // 2 + 320]
        high = new[row, y:y + 360, x:x + 640]
        canvas.paste(Image.fromarray(low).resize((640, 360), Image.Resampling.LANCZOS), (24, top + 33))
        canvas.paste(Image.fromarray(high), (688, top + 33))
    canvas.save(target, quality=97, subsampling=0)
    return preview


def audit(args, movie, record, plan):
    indices = [i * COUNT + frame for i, shot in enumerate(SHOTS) for frame in SAMPLES[shot.name]]
    selected = frames(args, movie, indices, 768, 432)
    samples = {shot.name: selected[3 * i:3 * i + 3] for i, shot in enumerate(SHOTS)}
    matched = landmarks(args, movie, record["sources"])
    stability = Stability()
    levels = compare_levels(args, movie, plan, observe=stability.observe)
    if levels["impact"]["mean_luma"][0] > 1. or levels["dawn"]["mean_luma"][-1] > 1.:
        raise ValueError("Fades failed to reach black")
    cuts = {}
    for left, right in zip(SHOTS, SHOTS[1:]):
        cuts[right.name] = [levels[left.name]["mean_luma"][-1], levels[right.name]["mean_luma"][0]]
    report = dict(video=record["video"], levels=levels, cuts=cuts, landmarks=matched,
                  quiet_tiles=stability.results)
    if args.reference is not None:
        report["reference"] = reference_study(args, samples)
    if args.footage is not None:
        report["extinction"] = extinction(args, movie)
    sheet(samples, args.output / "review.jpg", plan=plan, edition="38D")
    preview = detail_sheet(args, movie, args.output / "detail.jpg")
    boundaries = [COUNT * 2 - 1, COUNT * 2, COUNT * 3 - 1, COUNT * 3]
    continuity = dict(indices=boundaries)
    for label, path in (("phase38c", preview), ("phase38d", movie)):
        pixels = frames(args, path, boundaries, 768, 432)
        continuity[label] = (pixels @ RGB).mean(axis=(1, 2)).tolist()
    report["pencil_cuts"] = continuity
    publish(args.output / "validation.json", report)
