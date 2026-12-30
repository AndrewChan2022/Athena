"""Publish the two playback revisions against the sealed 38D movie, without recoding other shots."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2

from production.candle_finish import FIRST_SMOKE
from validation.candle_playback_check import check, measure_motion
from production.candle_delivery import analyze
from production.cinematic import (ASSETS, COUNT, SHOTS, TOTAL, chapter_metadata, check_package, probe)
from validation.cinematic_review import extinction
from validation.foam_stability import report
from production.masters import identity
from production.jobs import BASE, digest, publish
from validation.production_review import MOVIE as PRIOR, verify as verify_prior
from validation.soap_stability import decode
from validation.verification import ffmpeg, inspect, seal


BASELINE = "2807eaf94f13b7a6de84ad8dbdadcd3028c763dd8607e42706f3667245e25577"
MOVIE = "Morning-38E.mp4"
REVISED = {"bubbles", "candle"}


def extract(args, movie, folder, index, name):
    clip = folder / f"{name}-38d.mp4"
    ffmpeg(args, "-ss", str(index * 4), "-i", movie, "-map", "0:v:0", "-map_chapters", "-1",
           "-map_metadata", "-1", "-frames:v", str(COUNT), "-c:v", "copy", clip)
    probe(args, clip, COUNT)
    return clip


def validate_foam(result):
    for key in ("rms", "chromatic_rms", "integer_rms", "fastest_quartile_rms",
                "worst_transition_rms", "brightness_second_difference_rms"):
        if result[key]["after"] >= result[key]["before"]:
            raise ValueError(f"Regression in {key}")
    for edge, rms in zip(result["per_pane_native_edges"], result["per_pane_rms"], strict=True):
        if rms["after"] >= rms["before"] or edge["after"] < edge["before"]:
            raise ValueError(f"Reflection lost contrast or stability at {edge['seed']}")


def validate_chapters(record, prior):
    if record["spec"]["edition"] != "38E" or record["spec"]["baseline"] != BASELINE:
        raise ValueError("Wrong production edition")
    for index, (shot, item) in enumerate(zip(SHOTS, record["sources"], strict=True)):
        section = slice(index * COUNT, (index + 1) * COUNT)
        hashes = record["frames"][section]
        if item["shot"] != shot.name or item["decoded"] != identity(hashes):
            raise ValueError(f"Unexpected chapter at {index}")
        if shot.name not in REVISED:
            if hashes != prior["frames"][section]:
                raise ValueError(f"Changed retained chapter {shot.name}")
        elif item["control"] != identity(prior["frames"][section]) or hashes == prior["frames"][section]:
            raise ValueError(f"Missing revision at {shot.name}")
        if shot.name == "candle" and hashes[:FIRST_SMOKE] != prior["frames"][section][:FIRST_SMOKE]:
            raise ValueError("Flame or extinction changed before smoke correction")


def verify(args, folder, prior):
    movie = folder / MOVIE
    probe(args, movie, TOTAL, chapters=True)
    record = check_package(args, movie, TOTAL)
    validate_chapters(record, prior)
    for item in record["sources"]:
        if item["shot"] in REVISED:
            path = folder / (item["shot"] + ".mp4")
            if digest(path) != item["clip"] or identity(inspect(args, path, COUNT)[1]) != item["decoded"]:
                raise ValueError("Changed chapter export")
    return record


def assemble_chapters(args, control, prior, stage, work, revisions, movie_name, spec):
    """Stream-copy verified chapters, checking each decoded frame after the join."""
    clips = []
    entries = []
    expected = []
    for index, shot in enumerate(SHOTS):
        name = shot.name
        source = extract(args, control, work, index, name)
        hashes = prior["frames"][index * COUNT:(index + 1) * COUNT]
        if inspect(args, source, COUNT)[1] != hashes:
            raise ValueError(f"Unexpected baseline frames at {name}")
        clip = source
        entry = dict(shot=name, control=identity(hashes))
        if name in revisions:
            clip = stage / (name + ".mp4")
            shutil.copyfile(revisions[name], clip)
            probe(args, clip, COUNT)
            hashes = inspect(args, clip, COUNT)[1]
        entries.append(dict(entry, decoded=identity(hashes), clip=digest(clip)))
        clips.append(clip)
        expected.extend(hashes)
    listing = work / "clips.txt"
    lines = []
    for path in clips:
        escaped = path.resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    listing.write_text("\n".join(lines) + "\n", encoding="utf8")
    metadata = work / "chapters.ffmeta"
    metadata.write_text(chapter_metadata(), encoding="utf8")
    movie = stage / movie_name
    ffmpeg(args, "-safe", "0", "-f", "concat", "-i", listing, "-i", metadata,
           "-map", "0:v:0", "-map_metadata", "1", "-map_chapters", "1", "-an",
           "-c:v", "copy", "-movflags", "+faststart", movie)
    seal(args, movie, spec, entries, expected)


def conform(args, control, prior, stage, work):
    revisions = {name: getattr(args, name) for name in REVISED}
    spec = dict(edition="38E", baseline=BASELINE, fps=24, width=1920)
    assemble_chapters(args, control, prior, stage, work, revisions, MOVIE, spec)
    return verify(args, stage, prior)


def comparison(args, name, work, stage):
    # Use the exact RGB decode measured by the analysis tools. The extra gain
    # for both smoke images is confined to this inspection movie.
    crop = "480:540:720:0" if name == "candle" else "480:540:428:100"
    count = 48 if name == "candle" else COUNT
    start = COUNT - count
    transform = f"trim=start_frame={start},setpts=PTS-STARTPTS,format=rgb24,crop={crop}"
    if name == "candle":
        transform += ",lutrgb=r=4*val:g=4*val:b=4*val"
    graph = f"[0:v]{transform}[a];[1:v]{transform}[b];[a][b]hstack,scale=1920:1080:flags=neighbor[out]"
    target = stage / (name + "-compare.mp4")
    ffmpeg(args, "-i", work / (name + "-38d.mp4"), "-i", stage / (name + ".mp4"),
           "-filter_complex", graph, "-map", "[out]", "-an", "-c:v", "libx264rgb",
           "-crf", "0", "-preset", "fast", "-movflags", "+faststart", target)
    inspect_frame = 7 if name == "candle" else 41
    ffmpeg(args, "-i", target, "-vf", f"select=eq(n\\,{inspect_frame})",
           "-frames:v", "1", stage / (name + "-compare.png"))


def audit(args, stage, work, record):
    foam = report(decode(args.ffmpeg, work / "bubbles-38d.mp4", 1920),
                  decode(args.ffmpeg, stage / "bubbles.mp4", 1920))
    validate_foam(foam)
    old = work / "candle-38d.mp4"
    new = stage / "candle.mp4"
    motion = measure_motion(args.frames, old, new, args.ffmpeg)
    check(motion)
    args.video = [old, new]
    delivery = analyze(args)
    ref = delivery[new.name]["reference_to_video"]
    if ref["retained_at_original_positions"] != ref["reference_strips"]:
        raise ValueError("Lost an earlier 432p reference fold")
    result = dict(baseline=BASELINE, video=record["video"], foam=foam, smoke=motion, delivery=delivery)
    if args.footage is not None:
        result["extinction"] = extinction(args, stage / MOVIE)
    publish(stage / "validation.json", result)
    for name in sorted(REVISED):
        comparison(args, name, work, stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "build", "verify"))
    parser.add_argument("output", type=Path, nargs="?", default=ASSETS / "phase38e")
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--bubbles", type=Path)
    parser.add_argument("--candle", type=Path)
    parser.add_argument("--frames", type=Path, default=BASE / "target/37d-native1080")
    parser.add_argument("--reference", type=Path, default=BASE / "target/37grain-sp-final")
    parser.add_argument("--footage", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()
    args.width = 1920
    cv2.setNumThreads(3)
    control = args.assets / "phase38d" / PRIOR
    if digest(control) != BASELINE:
        raise ValueError("Changed 38D control")
    prior = verify_prior(args, control)
    if args.action == "verify":
        record = verify(args, args.output, prior)
        validation = json.loads((args.output / "validation.json").read_text("utf8"))
        if validation["video"] != record["video"] or validation["baseline"] != BASELINE:
            raise ValueError("Measurements refer to another edit")
        check(validation["smoke"])
        validate_foam(validation["foam"])
    elif args.action == "extract":
        args.output.mkdir(parents=True, exist_ok=True)
        extract(args, control, args.output, 4, "bubbles")
        extract(args, control, args.output, 5, "candle")
    else:
        if args.output.exists() or not args.candle or not args.bubbles:
            parser.error("Provide --bubbles and --candle and an unused output directory")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as folder:
            work = Path(folder)
            stage = work / "delivery"
            stage.mkdir()
            record = conform(args, control, prior, stage, work)
            audit(args, stage, work, record)
            stage.rename(args.output)
    print(f"38E {args.action} succeeded")


if __name__ == "__main__":
    main()
