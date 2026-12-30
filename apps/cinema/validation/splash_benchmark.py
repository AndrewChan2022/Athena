"""Matched independent-seed oak studies. Keep the scene, solver and shutter fixed."""
import argparse
import json
import re
import shutil
from pathlib import Path
import subprocess

import numpy as np

from production.jobs import digest, environment


def verify_pairs(log, spec):
    profiles = re.findall(r"^profile frame=(\d+) .*?triangles=(\d+) exposure=(\S+) shutter_times=(\d+)",
                          log, re.MULTILINE)
    reference = re.findall(r"^reference frame=(\d+) spp=(\d+) triangles=(\d+)", log, re.MULTILINE)
    if len(profiles) != spec["count"] or len(reference) != len(profiles):
        raise ValueError("Missing paired reference exposures")
    sizes = []
    for i, (primary, paired) in enumerate(zip(profiles, reference)):
        index, size, exposure, times = primary
        if int(index) != spec["first"] + i or float(exposure) != 1. or int(times) != spec["shutter_times"]:
            raise ValueError("Unexpected exposure or frame order")
        if paired != (index, str(spec["series"]["reference"]["samples"]), size):
            raise ValueError("Different frame, sample budget or geometry in paired reference")
        sizes.append(int(size))
    return sizes


def render(args):
    if args.width < 160 or args.width % 32 or args.times < 2 or args.times > 32:
        raise ValueError("Use multiples of 32 pixels and 2 to 32 shutter times")
    if not 0 <= args.first < args.first + args.count <= 192 or args.count < 5:
        raise ValueError("Expected at least five consecutive splash frames")
    if not 0 < args.samples < args.reference or any(n % args.times for n in (args.samples, args.reference)):
        raise ValueError("Use an increased reference budget and whole shutter cycles")
    root = args.output
    if not 0.5 <= args.aperture <= 128.:
        raise ValueError("Expected a finite aperture from f/0.5 to f/128")
    root.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root.parent).free < args.count * args.width ** 2 * 80 + 1024 ** 3:
        raise ValueError("Reserve space for full guides, reference beauty, reconstruction and previews")
    root.mkdir()
    spec = dict(width=args.width, first=args.first, count=args.count, mode=args.mode,
                shutter_times=args.times, fps=48, angle=270, f_number=args.aperture, solver=args.solver, side_lit=args.side_lit,
                cinema=digest(args.cinema), series={})
    folder = root / "render"
    settings = dict(PRISM_CAPILLARY=args.mode, PRISM_RIG="original", PRISM_GRADE="off",
                    PRISM_EXR_CHANNELS="full", PRISM_EXR_SPACE="srgb",
                    PRISM_SHUTTER_TIMES=str(args.times), PRISM_REFERENCE_SPP=str(args.reference),
                    PRISM_PROFILE="1")
    if args.side_lit:
        settings["PRISM_OAK_STUDIO"] = "side-lit"
    command = [args.cinema, "study", "splash", f"{args.first}..{args.first + args.count}",
               str(args.width), str(args.samples), folder, "spatial", "270", str(args.aperture), "auto", args.solver, "48"]
    with (root / "render.log").open("x") as log:
        subprocess.run(command, env=environment(settings), stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    for label, spp, seed in [("input", args.samples, 0), ("reference", args.reference, 1000003)]:
        folder = root / "render"
        if label == "reference":
            folder = folder / label
        files = []
        # Use a distinct numbered sequence for the offline developer.
        linear = root / f"{label}-linear"
        linear.mkdir()
        for i in range(args.count):
            source = folder / f"splash-{args.first+i:03}.exr"
            local = linear / f"splash-{i:03}.exr"
            source.rename(local)
            files.append(digest(local))
        spec["series"][label] = dict(samples=spp, seed_offset=seed, sha256=files)
    verify_pairs((root / "render.log").read_text("utf8"), spec)
    if spec["cinema"] != digest(args.cinema):
        raise ValueError("Renderer changed during the study")
    (root / "study.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf8")


def decode(ffmpeg, directory, spec):
    pattern = directory / "splash-%03d.png"
    command = [ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", pattern,
               "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    pixels = subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout
    width = spec["width"]
    return np.frombuffer(pixels, np.uint8).reshape(spec["count"], width * 9 // 16, width, 3)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def gradients(rgb):
    y, x = np.gradient(rgb.mean(axis=3), axis=(1, 2))
    return np.hypot(y, x)


def compare(control, candidate, reference, *, paired=False):
    if control.shape != reference.shape or candidate.shape != reference.shape or len(control) < 5:
        raise ValueError("Expected three aligned sequences of at least five exposures")
    if np.array_equal(control, reference):
        raise ValueError("Reference must have an independent sample stream")
    # Temporal filtering before exposure pairing can affect both end pairs.
    if not paired and not np.array_equal(control[[0, -1]], candidate[[0, -1]]):
        raise ValueError("Reconstruction changed a boundary frame")
    height, width = control.shape[1:3]
    # All regions and edge locations are fixed before inspecting the candidate.
    regions = dict(crown=(0.33, 0.28, 0.70, 0.74), ceramic=(0.045, 0.13, 0.24, 0.45),
                   egg=(0.78, 0.32, 0.92, 0.5), wood=(0.08, 0.75, 0.31, 0.93))
    results = {}
    for name, (x0, y0, x1, y1) in regions.items():
        crop = np.s_[1:-1, round(y0 * height):round(y1 * height), round(x0 * width):round(x1 * width)]
        target = reference[crop].astype(np.float32)
        gradient = gradients(target)
        strong = gradient >= np.percentile(gradient, 95)
        motion = np.abs(np.diff(target.mean(axis=3), axis=0))
        moving = motion >= max(1., np.percentile(motion, 85))
        rows = dict(reference_edge=float(gradient[strong].mean()))
        for key, clip in (("control", control), ("geometry", candidate)):
            values = clip[crop].astype(np.float32)
            error = values - target
            changes = np.diff(error, axis=0)
            rows[key] = dict(rgb_rmse=rms(error), temporal_rmse=rms(changes),
                             moving_rmse=rms(changes[moving]) if moving.any() else None,
                             native_edge=float(gradients(values)[strong].mean()))
        results[name] = rows
    return results


def develop_series(args, spec, target, inputs, levels, stride):
    count = spec["count"] // stride
    clips = []
    for label, source in inputs:
        frames = target / label
        subprocess.run([args.cinema, "develop", source, "splash", frames, str(stride), levels],
                       check=True, env=environment(dict(PRISM_GRADE="neutral")))
        if stride == 2 and label != "reference":
            mode = "--overlap" if label == "input" else "--geometry-finish"
            resolved = target / f"{label}-finished"
            subprocess.run([args.deflicker, frames, resolved, "splash", str(count), mode],
                           check=True, env=environment())
            frames = resolved
        clips.append(decode(args.ffmpeg, frames, dict(spec, count=count)))
    return compare(*clips, paired=stride == 2)


def evaluate(args):
    root = args.output
    spec = json.loads((root / "study.json").read_text("utf8"))
    if spec["cinema"] != digest(args.cinema):
        raise ValueError("Different Cinema binary")
    spec["paired_triangles"] = verify_pairs((root / "render.log").read_text("utf8"), spec)
    count = spec["count"]
    for name, source in spec["series"].items():
        files = [root / f"{name}-linear" / f"splash-{i:03}.exr" for i in range(count)]
        if [digest(path) for path in files] != source["sha256"]:
            raise ValueError("Changed EXR sequence")
    version = digest(args.deflicker)
    work = root / version
    work.mkdir()
    filtered = work / "linear"
    subprocess.run([args.deflicker, root / "input-linear", filtered, "splash", str(count), "--geometry"],
                   check=True, env=environment())
    levels = work / "exposures.txt"
    levels.write_text("1\n" * count, encoding="ascii")
    inputs = [("input", root / "input-linear"), ("geometry", filtered),
              ("reference", root / "reference-linear")]
    results = develop_series(args, spec, work, inputs, levels, 1)
    record = dict(study=spec, filter_sha256=version, measurements=results)
    if count >= 10 and count % 2 == 0 and spec["first"] % 2 == 0:
        record["delivery"] = develop_series(args, spec, work / "delivery", inputs, levels, 2)
    if digest(args.deflicker) != version or digest(args.cinema) != spec["cinema"]:
        raise ValueError("A binary changed during measurement")
    (work / "results.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    print(work)
    print(json.dumps(results["crown"], indent=2))
    if "delivery" in record:
        print("Paired exposures at 24 fps")
        print(json.dumps(record["delivery"]["crown"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cinema", required=True, type=Path)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--times", type=int, default=5)
    parser.add_argument("--first", type=int, default=78)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--reference", type=int, default=180)
    parser.add_argument("--aperture", type=float, default=1.25)
    parser.add_argument("--solver", choices=("flip", "apic"), default="flip")
    parser.add_argument("--side-lit", action="store_true")
    parser.add_argument("--mode", choices=("adaptive", "satellites", "swept", "sheet", "closure", "rim", "continuous", "calibrated"), default="satellites")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--deflicker", type=Path, help="Evaluate an existing study with this filter")
    args = parser.parse_args()
    if args.deflicker:
        evaluate(args)
    else:
        render(args)


if __name__ == "__main__":
    main()
