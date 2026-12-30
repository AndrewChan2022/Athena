"""Build the Phase 38B lighting comparison from Cinema frames and previous editions."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from production.cinematic import ASSETS, COUNT, MOVIE
from validation.cinematic_review import LOOK_SHA, REFERENCE, RGB, SAMPLES, appearance, frames, load_font
from production.masters import configuration
from production.morning import SHOTS, cinematic_lighting
from production.jobs import BASE, BINARY, digest, environment, publish
from validation.tabletop_review import SIZE, inventory, preview


SHOOT = [shot for shot in cinematic_lighting(SHOTS, {}) if shot.rig in ("tabletop", "twilight")]
CLIP = "Lighting-38B.mp4"


def render(args, shots=SHOOT):
    args.materials = BASE / "assets/studio"
    args.channels = "beauty"
    args.width = 1920
    for shot in shots:
        job = configuration(args, shot)
        env = environment(dict(job["environment"], PRISM_MATERIALS=str(args.materials.resolve()),
                               PRISM_SHUTTER_TIMES="4", PRISM_GRADE=shot.grade))
        cached = shot.solver == "cache"
        cache = args.work / f"{shot.name}.bin"
        if cached:
            subprocess.run([args.cinema, "bake", shot.name, cache], env=environment(), check=True)
        motion_spp = 128 if shot.morning_set and shot.name == "dawn" else 64
        for folder, width, spp, indices in (("native", 1920, 256, SAMPLES[shot.name]),
                                            ("motion", 960, motion_spp, ["all"])):
            for index in indices:
                sample = [str(index), str(width), str(spp), args.work / folder]
                lens = [str(shot.angle), str(job["stops"][shot.name]), "auto"]
                if cached:
                    command = ["path", cache, *sample, *lens, shot.filter]
                else:
                    command = ["study", shot.name, *sample, shot.filter, *lens, shot.solver]
                subprocess.run([args.cinema, *command], env=env, check=True)


def read_pngs(folder, hashes):
    images = []
    for filename, expected in sorted(hashes.items()):
        path = folder / filename
        if digest(path) != expected:
            raise ValueError(f"Changed source {filename}")
        with Image.open(path) as image:
            images.append(np.asarray(image.resize(SIZE, Image.Resampling.BOX)))
    return np.stack(images)


def compare(args, output):
    first = args.assets / "phase38a"
    kitchen = args.assets / "phase38b"
    original = json.loads((first / "validation.json").read_text(encoding="utf8"))
    study = json.loads((kitchen / "validation.json").read_text(encoding="utf8"))
    if (original["video"] != digest(first / MOVIE) or study["baseline"] != original["video"]
            or original["reference"]["sha256"] != LOOK_SHA):
        raise ValueError("Mismatched 38A or first tabletop edition")
    report = {}
    canvas = Image.new("RGB", (1600, 2010), "#101416")
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 14), "An Unlikely Morning    /    Phase 38B lighting", fill="#f6eee3", font=load_font(34, True))
    for row, shot in enumerate(SHOOT):
        name = shot.name
        indices = SAMPLES[name]
        ref = original["reference"]["comparisons"][name]
        if tuple(ref["edition_frames"]) != indices or tuple(ref["reference_frames"]) != REFERENCE[name]:
            raise ValueError(f"Unexpected comparison points for {name}")
        hashes = inventory(args.work / "native", name, indices, (1920, 1080))
        after = read_pngs(args.work / "native", hashes)
        for filename in hashes:
            shutil.copyfile(args.work / "native" / filename, output / filename)
        if name == "dawn":
            prior = "38A edit"
            offset = COUNT * next(i for i, entry in enumerate(SHOTS) if entry.name == name)
            before = frames(args, first / MOVIE, [offset + i for i in indices], *SIZE)
        else:
            prior = "First daylight pass"
            previous = study["comparisons"][name]["files"]["native"]
            if set(previous) != set(hashes):
                raise ValueError(f"Wrong prior frame set for {name}")
            before = read_pngs(kitchen, previous)
        report[name] = dict(prior=prior, frames=indices, reference_frames=REFERENCE[name],
                            before=appearance(before), after=appearance(after), reference=ref["reference"],
                            native=hashes, rig=shot.rig, grade=shot.grade)
        for line, (label, images) in enumerate([(prior, before), ("38B finish", after)]):
            top = 80 + 648 * row + 320 * line
            draw.text((24, top), f"{name.title()}    /    {label}", fill="#e6ba82", font=load_font(21, True))
            for column, (frame, pixels) in enumerate(zip(indices, images, strict=True)):
                left = 24 + 524 * column
                tile = Image.fromarray(pixels).resize((512, 288), Image.Resampling.LANCZOS)
                canvas.paste(tile, (left, top + 30))
                draw.text((left + 10, top + 37), f"{frame:03}", font=load_font(16),
                          fill="white", stroke_width=1, stroke_fill="black")
    canvas.save(output / "comparison.jpg", quality=95, subsampling=0)
    return report


def check_motion(args, movie):
    results = {}
    for row, shot in enumerate(SHOOT):
        name = shot.name
        decoded = frames(args, movie, [row * COUNT + i for i in range(COUNT)], 320, 180)
        means = (decoded @ RGB).mean(axis=(1, 2))
        steps = np.abs(np.diff(means))
        errors = []
        for i in SAMPLES[name]:
            with Image.open(args.work / "motion" / f"{name}-{i:03}.png") as source:
                expected = np.asarray(source.resize((320, 180), Image.Resampling.BOX), np.float32)
            errors.append(float(np.abs(decoded[i] - expected).mean()))
        if max(errors) > 4.:
            raise ValueError(f"Unexpected encoding error or frame order in {name}")
        results[name] = dict(landmark_rgb_mae=errors, peak_mean_luma_change=float(steps.max()),
                             peak_at=int(steps.argmax()) + 1, p95_mean_luma_change=float(np.percentile(steps, 95)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--work", type=Path, default=BASE / "target/phase38finish")
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--cinema", type=Path, default=BINARY)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output directory")
    if args.render:
        args.work.mkdir(parents=True)
        render(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "edition"
        stage.mkdir()
        report = dict(comparisons=compare(args, stage), preview=preview(args, stage, SHOOT, CLIP))
        report["motion"] = check_motion(args, stage / CLIP)
        publish(stage / "validation.json", report)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
