"""Render the calibrated oak splash and replace just that chapter in the 38E edit."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from production.cinematic import ASSETS, COUNT, SHOTS, TOTAL, check_package, encode, probe
from production.cinematic import inventory as inventory_png
from production.masters import configuration, develop, identity, inventory, master_root, open_sequence
from validation.playback_review import MOVIE as CONTROL, assemble_chapters
from production.jobs import BINARY, digest, exclusive
from validation.verification import inspect

BASELINE = "1dc35161446f16b53f358369cfbd966675998a63b08b368d4bce9b92e0f2d990"
MOVIE = "Morning-Final.mp4"
SPLASH = next(shot for shot in SHOTS if shot.name == "splash")
SPEC = dict(edition="32B-final", baseline=BASELINE, fps=24, width=1920)


def settings(args):
    return argparse.Namespace(output=args.work, cinema=args.cinema, width=1920, channels="beauty",
                              reserve_mib=2048, calibrated_spray=True, oak_studio=True)


def render(args):
    options = settings(args)
    job = configuration(options, SPLASH)
    with exclusive(master_root(options, job)):
        sequence = open_sequence(options, job, resume=True)
        sequence.resume(SPLASH.name, 0, SPLASH.rate * 4)
        sequence.verify([SPLASH.name], 0, SPLASH.rate * 4)


def validate_source(source):
    job = source["job"]
    if (source["master"] != identity(job) or job["shot"] != SPLASH.name
            or job["fps"] != 48 or job["samples"] != SPLASH.spp or job["times"] != SPLASH.times
            or job["width"] != 1920 or job["mode"] != SPLASH.filter or job["solver"] != "flip"
            or job["channels"] != "beauty" or job["angle"] != SPLASH.angle
            or job["stops"] != {"splash": 6.3} or source["grade"] != SPLASH.grade):
        raise ValueError("Incorrect production splash settings")
    if job["environment"] != dict(PRISM_CAPILLARY="calibrated", PRISM_OAK_STUDIO="side-lit",
                                  PRISM_GRADE="off", PRISM_RIG=SPLASH.rig):
        raise ValueError("Missing calibrated oak setup")
    for name, count in (("linear", COUNT * 2), ("developed", COUNT)):
        if len(source[name]) != count or len(set(source[name])) != count:
            raise ValueError(f"Missing or repeated {name} frames")


def validate_chapters(record, prior, splash_frames):
    if len(record["frames"]) != TOTAL or len(prior["frames"]) != TOTAL:
        raise ValueError("Incomplete film")
    for index, (shot, item) in enumerate(zip(SHOTS, record["sources"], strict=True)):
        section = slice(index * COUNT, (index + 1) * COUNT)
        before = prior["frames"][section]
        after = record["frames"][section]
        if item["shot"] != shot.name or item["control"] != identity(before) or item["decoded"] != identity(after):
            raise ValueError(f"Chapter identity mismatch at {shot.name}")
        if shot == SPLASH:
            if after != splash_frames or len(set(after)) != COUNT or set(after).intersection(before):
                raise ValueError("Missing, duplicated or retained splash frame")
        elif after != before:
            raise ValueError(f"Changed retained chapter {shot.name}")


def verify(args, prior, folder):
    movie = folder / MOVIE
    probe(args, movie, TOTAL, chapters=True)
    record = check_package(args, movie, TOTAL)
    spec = record["spec"]
    if any(spec[key] != value for key, value in SPEC.items()):
        raise ValueError("Wrong edition or source movie")
    validate_source(spec["splash"])
    clip = folder / "splash.mp4"
    probe(args, clip, COUNT)
    if digest(clip) != record["sources"][SHOTS.index(SPLASH)]["clip"]:
        raise ValueError("Changed splash export")
    validate_chapters(record, prior, inspect(args, clip, COUNT)[1])


def build(args, control, prior, work, stage):
    options = settings(args)
    job = configuration(options, SPLASH)
    with exclusive(master_root(options, job)):
        rows = inventory(open_sequence(options, job, resume=False))
    develop(options, job, work, SPLASH.grade, expected=rows)
    frames = work / "frames"
    developed = inventory_png(frames, SPLASH.name)
    source = dict(master=identity(job), job=job, grade=SPLASH.grade, developed=developed,
                  linear=[row["files"]["exr"]["sha256"] for row in rows])
    validate_source(source)
    frames.rename(work / SPLASH.name)
    encoder = argparse.Namespace(work=work, ffmpeg=args.ffmpeg)
    clip = work / "calibrated.mp4"
    encode(encoder, SPLASH.name, clip, selection=("render", 0))
    assemble_chapters(args, control, prior, stage, work, {SPLASH.name: clip}, MOVIE, dict(SPEC, splash=source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("render", "build", "verify"))
    parser.add_argument("output", type=Path, nargs="?", default=ASSETS / "phase32-final")
    parser.add_argument("--work", type=Path, default=Path("target/phase32final/master"))
    parser.add_argument("--cinema", type=Path, default=BINARY)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()
    args.width = 1920
    if args.action == "render":
        render(args)
        return
    control = args.assets / "phase38e" / CONTROL
    if digest(control) != BASELINE:
        raise ValueError("Changed Phase 38E control")
    probe(args, control, TOTAL, chapters=True)
    prior = check_package(args, control, TOTAL)
    if args.action == "build":
        if args.output.exists():
            parser.error("Choose an unused delivery folder")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as folder:
            work = Path(folder)
            stage = work / "delivery"
            stage.mkdir()
            build(args, control, prior, work, stage)
            verify(args, prior, stage)
            stage.rename(args.output)
    else:
        verify(args, prior, args.output)
    print(f"Verified {TOTAL} frames with {TOTAL - COUNT} unchanged and {COUNT} replaced")


if __name__ == "__main__":
    main()
