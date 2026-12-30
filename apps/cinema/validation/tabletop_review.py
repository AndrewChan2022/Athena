"""Render and compare the two Phase 38B tabletop shots against the sealed 38A edit."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from production.cinematic import ASSETS, COUNT, MOVIE
from validation.cinematic_review import LOOK_SHA, REFERENCE, SAMPLES, appearance, frames, load_font
from production.masters import configuration
from production.morning import SHOTS, tabletop_shots
from production.jobs import BASE, BINARY, digest, environment, publish
from validation.verification import ffmpeg, inspect


TABLE = [shot for shot in tabletop_shots(SHOTS, {}) if shot.rig == "tabletop"]
SIZE = (768, 432)


def render(args):
    """Use one cache per pair. The studio lens is in metres and the set uses 5 cm units."""
    for shot in TABLE:
        job = configuration(args, shot)
        cache = args.work / f"{shot.name}.bin"
        subprocess.run([args.cinema, "bake", shot.name, cache], env=environment(), check=True)
        settings = dict(job["environment"], PRISM_MATERIALS=str(args.materials.resolve()),
                        PRISM_SHUTTER_TIMES="4", PRISM_GRADE=shot.grade)
        stop = job["stops"][shot.name]
        for folder, rig, width, spp, pupil, indices in (
            ("control", "window", 1920, 256, stop * 0.05, SAMPLES[shot.name]),
            ("native", "tabletop", 1920, 256, stop, SAMPLES[shot.name]),
            ("motion", "tabletop", 960, 64, stop, ["all"]),
        ):
            for index in indices:
                command = [args.cinema, "path", cache, str(index), str(width), str(spp),
                           args.work / folder, str(shot.angle), str(pupil), "auto", shot.filter]
                subprocess.run(command, env=environment(dict(settings, PRISM_RIG=rig)), check=True)


def inventory(folder, shot, indices, size):
    names = [f"{shot}-{i:03}.png" for i in indices]
    if sorted(path.name for path in folder.glob(f"{shot}-*.png")) != names:
        raise ValueError(f"Incomplete or unexpected {shot} frames in {folder}")
    hashes = {}
    for name in names:
        path = folder / name
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != size:
                raise ValueError(f"Unexpected frame format in {path}")
            image.verify()
        hashes[name] = digest(path)
    if len(set(hashes.values())) != len(names):
        raise ValueError(f"Duplicate {shot} frames in {folder}")
    return hashes


def stills(args, output):
    baseline = json.loads((args.edition / "validation.json").read_text(encoding="utf8"))
    movie = args.edition / MOVIE
    if digest(movie) != baseline["video"] or baseline["reference"]["sha256"] != LOOK_SHA:
        raise ValueError("Wrong 38A edit or reference")
    canvas = Image.new("RGB", (1624, 1900), "#101416")
    draw = ImageDraw.Draw(canvas)
    draw.text((28, 17), "An Unlikely Morning    /    Tabletop daylight", font=load_font(32, True), fill="#f2eee4")
    for column, label in enumerate(("38A   /   Published edit", "Control   /   Matched lens", "38B   /   Kitchen daylight")):
        draw.text((28 + column * 528, 73), label, font=load_font(20, True), fill="#dcba8a")
    results = {}
    for row, shot in enumerate(TABLE):
        name = shot.name
        ref = baseline["reference"]["comparisons"][name]
        if tuple(ref["edition_frames"]) != SAMPLES[name] or tuple(ref["reference_frames"]) != REFERENCE[name]:
            raise ValueError(f"Mismatched review landmarks for {name}")
        offset = COUNT * next(i for i, original in enumerate(SHOTS) if original.name == name)
        edition = frames(args, movie, [offset + i for i in SAMPLES[name]], *SIZE)
        stats = dict(edition=appearance(edition), reference=ref["reference"], frames=SAMPLES[name],
                     reference_frames=REFERENCE[name], files={})
        groups = [edition]
        for kind in ("control", "native"):
            folder = args.work / kind
            hashes = inventory(folder, name, SAMPLES[name], (1920, 1080))
            stats["files"][kind] = hashes
            samples = []
            for filename in hashes:
                with Image.open(folder / filename) as image:
                    samples.append(np.asarray(image.resize(SIZE, Image.Resampling.BOX)))
                if kind == "native":
                    shutil.copyfile(folder / filename, output / filename)
            groups.append(np.stack(samples))
            stats[kind] = appearance(groups[-1])
        if set(stats["files"]["native"].values()) & set(stats["files"]["control"].values()):
            raise ValueError(f"Identical control and kitchen renders for {name}")
        results[name] = stats
        for index, frame in enumerate(SAMPLES[name]):
            top = 110 + (row * 3 + index) * 294
            for column, group in enumerate(groups):
                tile = Image.fromarray(group[index]).resize((512, 288), Image.Resampling.LANCZOS)
                canvas.paste(tile, (28 + column * 528, top))
            draw.rectangle((28, top, 170, top + 27), fill="#101416")
            draw.text((35, top + 2), f"{name.title()}   {frame:03}", font=load_font(16), fill="#f2eee4")
    canvas.save(output / "comparison.jpg", quality=95, subsampling=0)
    return results


def preview(args, output, shots=TABLE, filename="Tabletop-38B.mp4"):
    movie = output / filename
    inputs = []
    sources = {}
    for shot in shots:
        folder = args.work / "motion"
        sources[shot.name] = inventory(folder, shot.name, range(COUNT), (960, 540))
        inputs.extend(["-framerate", "24", "-i", folder / (shot.name + "-%03d.png")])
    inputs_video = "".join(f"[{i}:v]" for i in range(len(shots)))
    filters = (f"{inputs_video}concat=n={len(shots)}:v=1:a=0,"
               "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p")
    ffmpeg(args, *inputs, "-filter_complex", filters, "-an", "-c:v", "libx264", "-crf", "13",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-movflags", "+faststart", movie)
    args.width = 960
    checks, decoded = inspect(args, movie, COUNT * len(shots))
    movie.with_suffix(".framemd5").write_bytes(checks)
    return dict(sha256=digest(movie), frames=len(decoded), sources=sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--work", type=Path, default=BASE / "target/phase38b")
    parser.add_argument("--cinema", type=Path, default=BINARY)
    parser.add_argument("--edition", type=Path, default=ASSETS / "phase38a")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--render", action="store_true", help="render into a fresh work directory first")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output directory")
    if args.render:
        args.work.mkdir(parents=True)
        args.materials = BASE / "assets/studio"
        args.fracture = True
        args.width = 1920
        args.channels = "beauty"
        render(args)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "edition"
        stage.mkdir()
        report = dict(baseline=digest(args.edition / MOVIE), comparisons=stills(args, stage),
                      preview=preview(args, stage))
        publish(stage / "validation.json", report)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
