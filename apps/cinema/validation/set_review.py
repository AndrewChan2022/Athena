"""Produce and verify a seven-chapter 38C review using four new Cinema sequences."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from production.cinematic import ASSETS, COUNT, MOVIE, TOTAL, chapter_metadata, probe
from validation.cinematic_review import SAMPLES, appearance, frames, load_font
from validation.lighting_review import read_pngs, render
from production.morning import SHOTS, morning_set
from production.jobs import BASE, BINARY, digest, publish
from validation.tabletop_review import SIZE, inventory
from validation.verification import ffmpeg, inspect


EDIT = "Morning-38C.mp4"
PREVIEW = (960, 540)
PLAN = morning_set(SHOTS, {})
NEW = [shot for shot in PLAN if shot.morning_set]


def inputs(args):
    prior = args.assets / "phase38a" / MOVIE
    first = json.loads((prior.parent / "validation.json").read_text(encoding="utf8"))
    finish = args.assets / "phase38b-finish"
    lighting = json.loads((finish / "validation.json").read_text(encoding="utf8"))
    if digest(prior) != first["video"]:
        raise ValueError("Changed 38A movie")
    sources = {}
    for i, shot in enumerate(PLAN):
        name = shot.name
        if not shot.morning_set:
            sources[name] = dict(source="38A", start=i * COUNT)
            continue
        native = inventory(args.work / "native", name, SAMPLES[name], (1920, 1080))
        motion = inventory(args.work / "motion", name, range(COUNT), PREVIEW)
        if name != "impact":
            record = lighting["comparisons"][name]
            if set(record["native"]) != set(native) or tuple(record["frames"]) != SAMPLES[name]:
                raise ValueError(f"Wrong previous comparison points for {name}")
        sources[name] = dict(source="38C", grade=shot.grade, rig=shot.rig, native=native, motion=motion)
    return prior, lighting, sources


def encode(args, prior, output):
    # Use the published middle three chapters together to preserve their relative timing.
    if [shot.name for shot in NEW] != ["impact", "hammer", "pencils", "dawn"]:
        raise ValueError("Unexpected chapter layout")
    movie = output / EDIT
    command = []
    filters = []
    for index, shot in enumerate(NEW):
        pattern = args.work / "motion" / (shot.name + "-%03d.png")
        command.extend(["-framerate", "24", "-i", pattern])
        effects = []
        if shot.name == "impact":
            effects.append("fade=in:0:10")
        elif shot.name == "dawn":
            effects.append("fade=out:80:15")
        effects.extend(["scale=out_color_matrix=bt709:out_range=tv", "format=yuv420p", "setsar=1"])
        filters.append(f"[{index}:v]" + ",".join(effects) + f"[{shot.name}]")
    command.extend(["-ss", "12", "-t", "12", "-i", prior])
    filters.append("[4:v]setpts=PTS-STARTPTS,scale=960:540:flags=area:in_range=pc:out_range=tv,"
                   "format=yuv420p,setsar=1[middle]")
    filters.append("[impact][hammer][pencils][middle][dawn]concat=n=5:v=1:a=0[edit]")
    metadata = output / "chapters.ffmeta"
    metadata.write_text(chapter_metadata(), encoding="utf8")
    ffmpeg(args, *command, "-f", "ffmetadata", "-i", metadata, "-filter_complex", ";".join(filters),
           "-map", "[edit]", "-map_metadata", "5", "-map_chapters", "5", "-an",
           "-c:v", "libx264", "-crf", "11", "-pix_fmt", "yuv420p", "-color_range", "tv",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-force_key_frames", "expr:gte(t,n_forced*4)", "-video_track_timescale", "12288",
           "-movflags", "+faststart", movie)
    probe(args, movie, TOTAL, full=False, chapters=True, size=PREVIEW)
    args.width = PREVIEW[0]
    checks, _ = inspect(args, movie, TOTAL)
    movie.with_suffix(".framemd5").write_bytes(checks)
    return movie


def check_cut(args, prior, movie, output):
    indices = [i * COUNT + index for i, shot in enumerate(PLAN) for index in SAMPLES[shot.name]]
    old = frames(args, prior, indices, 384, 216)
    edit = frames(args, movie, indices, 384, 216)
    canvas = Image.new("RGB", (1440, 1904), "#101416")
    draw = ImageDraw.Draw(canvas)
    draw.text((36, 24), "An Unlikely Morning", font=load_font(42, True), fill="#f5f1e9")
    draw.text((1404, 54), "38C   /   24 fps   /   540p review", font=load_font(20),
              fill="#d9b479", anchor="rm")
    report = {}
    for row, shot in enumerate(PLAN):
        top = 116 + row * 252
        draw.text((34, top + 50), f"{row + 1:02}   /   00:{4 * row:02}", font=load_font(18), fill="#d9b479")
        draw.text((34, top + 80), shot.title, font=load_font(20, True), fill="#f5f1e9")
        label = "New render" if shot.morning_set else "38A source"
        draw.text((34, top + 119), label, font=load_font(17), fill="#a6b1bb")
        errors = []
        for col, index in enumerate(SAMPLES[shot.name]):
            pos = 3 * row + col
            reference = old[pos].astype(np.float32)
            if shot.morning_set:
                with Image.open(args.work / "motion" / f"{shot.name}-{index:03}.png") as image:
                    reference = np.asarray(image.resize((384, 216), Image.Resampling.BOX), np.float32)
            errors.append(float(np.abs(reference - edit[pos]).mean()))
            left = 230 + col * 396
            canvas.paste(Image.fromarray(edit[pos]), (left, top))
            draw.text((left, top + 217), f"f{index:03}", font=load_font(16), fill="#a6b1bb")
        if max(errors) > 5.:
            raise ValueError(f"Check chapter order and range for {shot.name}: {errors}")
        group = edit[3 * row:3 * row + 3]
        report[shot.name] = dict(rgb_mae=errors, frames=SAMPLES[shot.name], appearance=appearance(group))
    canvas.save(output / "review.jpg", quality=95, subsampling=0)
    return report


def fade_gain(shot, index):
    if shot == "impact":
        return min(index / 10., 1.)
    if shot == "dawn":
        return min((95 - index) / 15., 1.)
    return 1.


def check_sequence(args, prior, movie):
    """Compare every encoded image in editorial order, including the two fades."""
    size = (160, 90)
    decoded = frames(args, movie, list(range(TOTAL)), *size)
    middle = frames(args, prior, list(range(3 * COUNT, 6 * COUNT)), *size)
    results = {}
    for row, shot in enumerate(PLAN):
        errors = []
        for i in range(COUNT):
            if shot.morning_set:
                path = args.work / "motion" / f"{shot.name}-{i:03}.png"
                with Image.open(path) as image:
                    expected = np.asarray(image.resize(size, Image.Resampling.BOX), np.float32)
                expected *= fade_gain(shot.name, i)
            else:
                expected = middle[(row - 3) * COUNT + i].astype(np.float32)
            actual = decoded[row * COUNT + i]
            errors.append(float(np.abs(expected - actual).mean()))
        if max(errors) > 5.:
            raise ValueError(f"Source mismatch in {shot.name} at {np.argmax(errors)}")
        results[shot.name] = dict(count=len(errors), mean_rgb_mae=float(np.mean(errors)),
                                  worst_rgb_mae=max(errors), worst_frame=int(np.argmax(errors)))
    return results


def compare(args, output, prior, lighting, sources):
    canvas = Image.new("RGB", (1600, 2670), "#101416")
    pen = ImageDraw.Draw(canvas)
    pen.text((24, 14), "An Unlikely Morning    /    Materials and composition",
             font=load_font(34, True), fill="#f6eee3")
    result = {}
    for row, shot in enumerate(NEW):
        name = shot.name
        hashes = sources[name]["native"]
        current = read_pngs(args.work / "native", hashes)
        for filename in hashes:
            shutil.copyfile(args.work / "native" / filename, output / filename)
        if name == "impact":
            label = "38A"
            before = frames(args, prior, list(SAMPLES[name]), *SIZE)
        else:
            label = "38B"
            before = read_pngs(args.assets / "phase38b-finish", lighting["comparisons"][name]["native"])
        result[name] = dict(source=label, before=appearance(before), after=appearance(current))
        for line, (title, images) in enumerate(((label, before), ("38C", current))):
            top = 74 + row * 650 + line * 320
            pen.text((24, top), f"{name.title()}   /   {title}", font=load_font(20, True), fill="#e6ba82")
            for col, pixels in enumerate(images):
                tile = Image.fromarray(pixels).resize((512, 288), Image.Resampling.LANCZOS)
                canvas.paste(tile, (24 + col * 524, top + 30))
    canvas.save(output / "comparison.jpg", quality=95, subsampling=0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--work", type=Path, default=BASE / "target/phase38c")
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--cinema", type=Path, default=BINARY)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output directory")
    if args.render:
        args.work.mkdir(parents=True)
        render(args, NEW)
    prior, lighting, sources = inputs(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "edition"
        stage.mkdir()
        movie = encode(args, prior, stage)
        report = dict(video=digest(movie), baseline=digest(prior), sources=sources,
                      sequence=check_sequence(args, prior, movie),
                      review=check_cut(args, prior, movie, stage),
                      comparisons=compare(args, stage, prior, lighting, sources))
        publish(stage / "validation.json", report)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
