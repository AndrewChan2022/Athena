"""Measure Phase 32B droplet trajectories and publish matched crops of the local film."""
import argparse
import json
from math import cos, dist, radians
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from validation.oak_photography import PATCHES, highlight_blobs, inspect_video, photograph, run


def prism_index(frame):
    """One affine alignment for both solves, anchored at contact and the earlier crown study."""
    return round(42 + (frame - 624) * 58 / 42)


def chain_centers(drops):
    """Count each central bead once even if several pairs are nearly collinear."""
    centers = 0
    for i, point in enumerate(drops):
        near = []
        for j, other in enumerate(drops):
            distance = dist(point[:3], other[:3])
            if i != j and 0. < distance <= 3 * (point[3] + other[3]):
                near.append([(other[k] - point[k]) / distance for k in range(3)])
        if any(sum(x * y for x, y in zip(a, b)) < cos(radians(150)) for a in near for b in near):
            centers += 1
    return centers


def flight(log, model_units=False):
    height_key = "z_model" if model_units else "z_m"
    velocity_key = "vertical_model_s" if model_units else "vertical_m_s"
    top_key = "top_model" if model_units else "top_m"
    observations = {}
    rebound = {}
    landing = None
    peak = None
    bulk = {}
    rim = {}
    front = {}
    fed_sections = None
    for line in log.splitlines():
        if line.startswith("fed section ticks "):
            fed_sections = int(line.split()[-1])
        if line.startswith("front "):
            _, tick, sectors, markers, counts = line.split(maxsplit=4)
            bins = json.loads(counts)
            if (len(bins) != 12 or sum(bins) != int(markers)
                    or sum(n >= 8 for n in bins) != int(sectors)):
                raise ValueError("Inconsistent front sector counts")
            front[int(tick)] = dict(occupied_sectors=int(sectors), markers=int(markers), bins=bins)
        if line.startswith("rim "):
            _, tick, sectors, markers = line.split()
            rim[int(tick)] = dict(occupied_sectors=int(sectors), markers=int(markers))
        if line.startswith("bulk "):
            _, tick, top, spread, active = line.split()
            bulk[int(tick)] = dict(top=float(top), radius_p95=float(spread), markers=int(active))
        if line.startswith("apex "):
            _, tick, height = line.split()
            peak = dict(tick=int(tick), height=float(height))
        missing = re.fullmatch(r"flight (\d+) None", line)
        if missing and rebound and landing is None:
            landing = int(missing.group(1))
        if line.startswith("bead "):
            _, tick, *values = line.split()
            observations.setdefault(int(tick), []).append(tuple(map(float, values)))
        match = re.search(r"flight (\d+) .*?Some\(\(([-\d.]+), ([-\d.]+)\)\)", line)
        if match:
            tick, height, velocity = match.groups()
            rebound[int(tick)] = {height_key: float(height), velocity_key: float(velocity)}
    if not rebound or 330 not in rebound:
        raise ValueError("Incomplete rebound track")
    samples = []
    for tick in range(120, 251, 10):
        drops = observations[tick]
        sample = dict(tick=tick, airborne=len(drops), centers=chain_centers(drops))
        sample[top_key] = max(p[2] for p in drops)
        samples.append(sample)
    count = sum(row["airborne"] for row in samples)
    centers = sum(row["centers"] for row in samples)
    return dict(first_seen_tick=min(rebound), rebound=rebound, spray=samples,
                first_absent_tick=landing, apex=peak, bulk=bulk, rim=rim, front=front,
                fed_section_ticks=fed_sections, observations=count, centers=centers, center_fraction=centers / count)


def backdrop(ffmpeg, files):
    frames = []
    for path in files:
        raw = subprocess.check_output([ffmpeg, "-v", "error", "-xerror", "-i", path,
                                       "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
        frames.append(np.frombuffer(raw, np.uint8).reshape(1080, 1920, 3))
    return highlight_statistics(np.stack(frames))


def highlight_statistics(stack):
    result = photograph(stack)["highlights"]
    x0, y0, x1, y1 = PATCHES["background"]
    patch = stack[:, round(y0 * 1080):round(y1 * 1080), round(x0 * 1920):round(x1 * 1920)]
    luma = patch.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    distances = []
    upper_rows = []
    for frame in luma:
        points = [blob[:2] for blob in highlight_blobs(frame)]
        if points:
            upper_rows.append(min(y for _, y in points) + round(y0 * 1080))
        if len(points) >= 2:
            for i, point in enumerate(points):
                distances.append(min(dist(point, q) for j, q in enumerate(points) if i != j))
    result["top_rows_px"] = upper_rows
    result["median_top_px"] = float(np.median(upper_rows)) if upper_rows else None
    result["spacing_samples"] = len(distances)
    result["median_nearest_px"] = float(np.median(distances)) if distances else None
    return result


def publish(args, scratch):
    start = 622
    count = 86
    names = ["Original film", "Previous", "Calibrated"]
    if args.calibrated:
        names = ["Original film", "Continuous sheet", "Final calibration"]
    elif args.continuous:
        names = ["Original film", "Rim feed", "Continuous sheet"]
    elif args.rim:
        names = ["Original film", "Cavity closure", "Rim feed"]
    elif args.closure:
        names = ["Original film", "Calibrated sheet", "Cavity closure"]
    run(args.ffmpeg, "-ss", str(start / 24), "-i", args.film, "-frames:v", str(count),
        "-start_number", str(start), scratch / "film-%03d.png")
    frames = []
    for frame in range(start, start + count):
        source = f"splash-{prism_index(frame):03d}.png"
        paths = [scratch / f"film-{frame:03d}.png", args.previous / source, args.current / source]
        for column, path in enumerate(paths):
            # A file list works across volumes and avoids re-encoding the render inputs.
            filename = path.resolve().as_posix().replace("'", "'\\''")
            with (scratch / f"{column}.txt").open("a", encoding="utf8") as stream:
                stream.write(f"file '{filename}'\n")
        frames.append(paths)

    font = args.font.resolve().as_posix().replace(":", "\\:")
    parts = []
    inputs = []
    for column, name in enumerate(names):
        inputs.extend(["-f", "concat", "-safe", "0", "-i", scratch / f"{column}.txt"])
        parts.append(f"[{column}:v]settb=expr=1/24,setpts=N,crop=640:1080,drawtext=fontfile='{font}':"
                     f"text='{name}':x=22:y=25:fontsize=27:fontcolor=white:"
                     f"box=1:boxcolor=black@0.60:boxborderw=9[v{column}]")
    parts.append("[v0][v1][v2]hstack=inputs=3")
    video = args.output / "comparison.mp4"
    run(args.ffmpeg, *inputs, "-filter_complex", ";".join(parts), "-r", "24", "-an", "-pix_fmt", "yuv420p",
        "-c:v", "libx264", "-preset", "fast", "-crf", "13", "-movflags", "+faststart", video)
    report = dict(comparison=inspect_video(args.ffmpeg, video, count))
    report["reference_frames"] = list(range(661, 671))
    report["prism_frames"] = list(map(prism_index, report["reference_frames"]))
    report["backdrop"] = {}
    for column, name in enumerate(names):
        files = [frames[i - start][column] for i in report["reference_frames"]]
        report["backdrop"][name] = backdrop(args.ffmpeg, files)

    labels = []
    for i, name in enumerate(names):
        labels.append(f"[{i}:v]crop=1220:952,scale=610:476:flags=lanczos,drawtext=fontfile='{font}':"
                      f"text='{name}':x=18:y=17:fontsize=21:fontcolor=white:"
                      f"box=1:boxcolor=black@0.60:boxborderw=7[v{i}]")
    labels.append("[v0][v1][v2]hstack=inputs=3")
    stills = [(666, "comparison.png")]
    if args.rim or args.continuous or args.calibrated:
        stills.append((679, "late-crown.png"))
    for frame, filename in stills:
        inputs = []
        for path in frames[frame - start]:
            inputs.extend(["-i", path])
        run(args.ffmpeg, *inputs, "-filter_complex", ";".join(labels), "-frames:v", "1", args.output / filename)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("film", "previous", "current", "log", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--previous-log", type=Path)
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument("--calibrated", action="store_true", help="compare continuous and calibrated masters")
    preset.add_argument("--continuous", action="store_true", help="compare rim feed to continuous sheets")
    preset.add_argument("--rim", action="store_true", help="compare closure to rim feed")
    preset.add_argument("--closure", action="store_true",
                        help="compare the calibrated fine sheet to the cavity-closure preset")
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/segoeui.ttf"))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        report = publish(args, Path(folder))
    model_units = args.closure or args.rim or args.continuous or args.calibrated
    report["current"] = flight(args.log.read_text(encoding="utf-8-sig"), model_units)
    if args.previous_log:
        report["previous"] = flight(args.previous_log.read_text(encoding="utf-8-sig"), model_units)
    (args.output / "calibration.json").write_text(json.dumps(report, indent=4) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
