"""Compare one calibrated 48 fps master, the paired exposures and final AVC delivery."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from production.cinematic import ASSETS, COUNT, SHOTS, TOTAL, check_package
from validation.cinematic_review import LOOK_SHA, frames, luma_stream
from production.final_cut import MOVIE, SPLASH, settings, validate_source
from production.masters import configuration, inventory, master_root, open_sequence
from production.jobs import BINARY, digest, environment, exclusive, publish
from validation.production_audit import Stability
from validation.splash_calibration import flight, highlight_statistics, prism_index, publish as compare


def paired_indices(numbers):
    """Match each reference instant to one pair, counting each output frame once."""
    return sorted({prism_index(index) // 2 for index in numbers})


def levels(args, work, movie):
    stability = Stability()
    reference = luma_stream(args, work, COUNT, SPLASH.name)
    delivery = luma_stream(args, movie, COUNT)
    errors = []
    mean_codes = []
    try:
        for index, (source, encoded) in enumerate(zip(reference, delivery, strict=True)):
            errors.append(float(np.abs(encoded.astype(np.float32) - source).mean()))
            mean_codes.append(float(encoded.mean()))
            stability.observe(SPLASH.name, index, source, encoded)
    finally:
        reference.close()
        delivery.close()
    quiet = stability.results[SPLASH.name]
    if len(quiet) != COUNT - 1:
        raise ValueError("Missing quiet-tile pairs")
    return dict(mean_luma=mean_codes, frame_mae=errors, quiet_tiles=quiet)


def audit(args, scratch):
    movie = args.output / MOVIE
    record = check_package(args, movie, TOTAL)
    source = record["spec"]["splash"]
    validate_source(source)
    if digest(args.film) != LOOK_SHA:
        raise ValueError("Wrong reference film for the selected events")
    options = settings(args)
    job = configuration(options, SPLASH)
    if source["job"] != job:
        raise ValueError("Different production master")
    root = master_root(options, job)
    with exclusive(root):
        rows = inventory(open_sequence(options, job, resume=False))
        if [row["files"]["exr"]["sha256"] for row in rows] != source["linear"]:
            raise ValueError("Changed source frames")
        exposures = scratch / "exposures.txt"
        exposures.write_text("".join(f"{row['exposure']}\n" for row in rows), encoding="ascii")
        args.current = scratch / "individual"
        for stride, path in [(1, args.current), (2, scratch / SPLASH.name)]:
            subprocess.run([args.cinema, "develop", root / "frames", SPLASH.name, path, str(stride), exposures],
                           check=True, env=environment(dict(PRISM_GRADE=SPLASH.grade)))
    paired = [scratch / SPLASH.name / f"splash-{index:03}.png" for index in range(COUNT)]
    if [digest(path) for path in paired] != source["developed"]:
        raise ValueError("Changed exposure pairing")
    comparison_args = argparse.Namespace(**vars(args))
    comparison_args.calibrated = True
    comparison_args.rim = False
    comparison_args.continuous = False
    comparison_args.closure = False
    comparison_args.output = scratch / "review"
    comparison_args.output.mkdir()
    comparison = scratch / "comparison"
    comparison.mkdir()
    results = compare(comparison_args, comparison)
    results["film"] = digest(args.film)
    results["video"] = record["video"]
    results["master"] = source["master"]
    results["trajectory"] = flight(args.log.read_text(encoding="utf-8-sig"), model_units=True)
    indices = paired_indices(results["reference_frames"])
    start = SHOTS.index(SPLASH) * COUNT
    selected = frames(args, movie, [start + i for i in indices], 1920, 1080)
    results["delivery"] = dict(indices=indices, highlights=highlight_statistics(selected))
    results["levels"] = levels(args, scratch, args.output / "splash.mp4")
    for artifact in comparison_args.output.iterdir():
        destination = args.output / artifact.name
        if destination.exists() and digest(destination) != digest(artifact):
            raise ValueError(f"Unexpected existing comparison at {destination}")
        if not destination.exists():
            artifact.rename(destination)
    publish(args.output / "validation.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("film", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path, default=ASSETS / "phase32-final")
    parser.add_argument("--work", type=Path, default=Path("target/phase32final/master"))
    parser.add_argument("--cinema", type=Path, default=BINARY)
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/segoeui.ttf"))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    args.width = 1920
    with TemporaryDirectory(dir=args.work) as folder:
        audit(args, Path(folder))


if __name__ == "__main__":
    main()
