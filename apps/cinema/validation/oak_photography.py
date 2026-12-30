"""Compare paired 1080p Prism exposures with the local 24 fps wooden splash shot."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from scipy import ndimage

from production.jobs import digest, publish
from validation.splash_benchmark import decode, verify_pairs


# Manual event alignment. Each film center is compared with delivery index 5.
WINDOWS = {"rise": (64, 636), "middle": (90, 666), "breakup": (116, 676)}
PATCHES = {
    "mug": (0.075, 0.20, 0.21, 0.41),
    "wood": (0.075, 0.75, 0.26, 0.90),
    "egg": (0.79, 0.36, 0.893, 0.50),
    "crown": (0.33, 0.33, 0.68, 0.77),
    "background": (0.39, 0.04, 0.70, 0.31),
}


def highlight_blobs(patch):
    # Detect compact bright patches against the dark background. A highlight
    # may be part of a strand. These are image features, never a particle census.
    mask = patch > 77.
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    areas = np.bincount(labels.ravel())
    for index, (y, x) in enumerate(ndimage.find_objects(labels), 1):
        w = x.stop - x.start
        h = y.stop - y.start
        if x.start == 0 or y.start == 0 or x.stop == patch.shape[1] or y.stop == patch.shape[0]:
            continue
        if 10 <= areas[index] <= 900 and max(w, h) <= 52:
            yield (x.start + x.stop) * 0.5, (y.start + y.stop) * 0.5, 2. * np.sqrt(areas[index] / np.pi)


def highlights(patch):
    blobs = list(highlight_blobs(patch))
    return [b[2] for b in blobs], [b[1] for b in blobs]


def photograph(frames):
    if frames.ndim != 4 or frames.shape[1:] != (1080, 1920, 3) or not len(frames):
        raise ValueError("Expected native 1920 x 1080 RGB frames")
    results = {}
    for name, (x0, y0, x1, y1) in PATCHES.items():
        rgb = frames[:, round(y0 * 1080):round(y1 * 1080), round(x0 * 1920):round(x1 * 1920)]
        luma = rgb.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        results[name] = dict(mean=float(luma.mean()), percentiles_5_50_95=np.percentile(luma, [5, 50, 95]).tolist(),
                             vertical_contrast=float(np.abs(np.diff(luma, axis=1)).mean()))
        if name == "background":
            sizes = []
            locations = []
            per_frame = []
            for patch in luma:
                widths, centers = highlights(patch)
                sizes.extend(widths)
                locations.extend(centers)
                per_frame.append(len(widths))
            results["highlights"] = dict(counts=per_frame,
                                         median_diameter_px=float(np.median(sizes)) if sizes else None,
                                         median_y_px=float(np.median(locations) + round(y0 * 1080)) if sizes else None)
    return results


def moving_edges(control, prism, reference):
    """Measure temporal residual and contrast where a strong edge moves."""
    if control.shape != reference.shape or prism.shape != reference.shape or len(reference) < 5:
        raise ValueError("Expected three matching clips with interior frames")
    height, width = reference.shape[1:3]
    roi = np.s_[1:-1, round(height * 0.07):round(height * 0.78),
                round(width * 0.32):round(width * 0.72)]

    def luminance(clip):
        return clip[roi].astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

    def contrast(luma):
        dy, dx = np.gradient(luma, axis=(1, 2))
        return np.hypot(dx, dy)

    target = luminance(reference)
    gradient = contrast(target)
    threshold = max(8., float(np.percentile(gradient, 95)))
    mask = (np.abs(np.diff(target, axis=0)) >= 8.) & (np.maximum(gradient[1:], gradient[:-1]) >= threshold)
    if not mask.any():
        return None
    edges = np.zeros(gradient.shape, dtype=bool)
    edges[:-1] |= mask
    edges[1:] |= mask
    edges &= gradient >= threshold
    result = dict(samples=int(mask.sum()), threshold=threshold, reference_edge=float(gradient[edges].mean()))
    for name, clip in (("control", control), ("geometry", prism)):
        values = luminance(clip)
        residual = np.diff(values - target, axis=0)[mask]
        result[name] = dict(rmse=float(np.sqrt(np.mean(residual ** 2, dtype=np.float64))),
                            p95=float(np.percentile(np.abs(residual), 95)),
                            native_edge=float(contrast(values)[edges].mean()))
    return result


def verify_study(root, version, first):
    work = root / version
    result = json.loads((work / "results.json").read_text("utf8"))
    study = json.loads((root / "study.json").read_text("utf8"))
    study["paired_triangles"] = verify_pairs((root / "render.log").read_text("utf8"), study)
    if result["study"] != study or result["filter_sha256"] != version or "delivery" not in result:
        raise ValueError("Study and delivery measurements do not match")
    expected = dict(width=1920, count=20, first=first, fps=48, angle=270, shutter_times=7,
                    side_lit=True, solver="flip", f_number=6.3)
    if any(study[key] != value for key, value in expected.items()):
        raise ValueError("Expected a side-lit 1080p FLIP study at the specified event")
    if study["mode"] not in ("satellites", "swept", "sheet", "closure", "rim", "continuous"):
        raise ValueError("The comparison requires satellite breakup")
    for key, budget, seed in [("input", 70, 0), ("reference", 350, 1000003)]:
        series = study["series"][key]
        if series["samples"] != budget or series["seed_offset"] != seed or len(series["sha256"]) != 20:
            raise ValueError("Expected paired 70 and 350 sample streams")
    return result


def run(ffmpeg, *options):
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-n", *options], check=True)


def inspect_video(ffmpeg, path, count):
    log = subprocess.check_output([ffmpeg, "-v", "error", "-xerror", "-i", path,
                                   "-an", "-f", "framemd5", "-"], text=True)
    hashes = [row.rsplit(",", 1)[-1] for row in log.splitlines() if row and not row.startswith("#")]
    if len(hashes) != count or len(set(hashes)) != count or "1920x1080" not in log:
        raise ValueError(f"Missing, repeated or resized frames in {path}")
    return dict(frames=count, distinct=len(set(hashes)), sha256=digest(path))


def videos(args, scratch, count):
    results = {}
    # All clips play at one quarter speed. Crops keep exactly one source
    # pixel per output pixel. Each cut begins a separate interval.
    for name, sources in [("film-vs-prism", ["film", "prism"]),
                          ("prism", ["prism"]),
                          ("reconstruction", ["control", "prism", "reference"])]:
        target = args.output / (name + ".mp4")
        inputs = []
        for source in sources:
            inputs.extend(["-framerate", "6", "-i", scratch / f"{source}-%03d.png"])
        if len(sources) > 1:
            width = 1920 // len(sources)
            labels = dict(film="Original film", control="Overlap", prism="Prism  /  Geometry",
                          reference="Prism  /  High sample")
            font = args.font.resolve().as_posix().replace(":", "\\:")
            parts = []
            for i, source in enumerate(sources):
                parts.append(f"[{i}:v]crop={width}:1080,drawtext=fontfile='{font}':"
                             f"text='{labels[source]}':x=22:y=24:fontsize=28:fontcolor=white:"
                             f"box=1:boxcolor=black@0.62:boxborderw=10[v{i}]")
            panels = "".join(f"[v{i}]" for i in range(len(sources)))
            parts.append(f"{panels}hstack=inputs={len(sources)}")
            inputs.extend(["-filter_complex", ";".join(parts)])
        run(args.ffmpeg, *inputs, "-an", "-pix_fmt", "yuv420p", "-c:v", "libx264",
            "-crf", "12", "-preset", "fast", "-movflags", "+faststart", target)
        results[name] = inspect_video(args.ffmpeg, target, count)
    return results


def compare_window(args, name, version, scratch, start):
    first, center = WINDOWS[name]
    root = args.studies / name
    record = verify_study(root, version, first)
    delivery = root / version / "delivery"
    original = scratch / name
    original.mkdir()
    run(args.ffmpeg, "-i", args.film, "-vf", f"trim=start_frame={center-5}:end_frame={center+5},setpts=PTS-STARTPTS",
        "-fps_mode", "passthrough", "-start_number", "0", original / "splash-%03d.png")
    folders = dict(film=original, control=delivery / "input-finished",
                   prism=delivery / "geometry-finished", reference=delivery / "reference")
    record["film_first"] = center - 5
    record["appearance"] = {}
    for label, folder in folders.items():
        if label in ("film", "prism"):
            pixels = decode(args.ffmpeg, folder, dict(width=1920, count=10))
            record["appearance"][label] = photograph(pixels)
        for i in range(10):
            shutil.copyfile(folder / f"splash-{i:03d}.png", scratch / f"{label}-{start+i:03d}.png")
    record["moving_edges"] = moving_edges(*(
        decode(args.ffmpeg, folders[key], dict(width=1920, count=10))
        for key in ("control", "prism", "reference")
    ))
    shutil.copyfile(folders["prism"] / "splash-005.png", args.output / f"{name}.png")
    run(args.ffmpeg, "-i", folders["film"] / "splash-005.png", "-i", args.output / f"{name}.png",
        "-filter_complex", "hstack=inputs=2", "-frames:v", "1", args.output / f"{name}-pair.png")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path)
    parser.add_argument("--film", type=Path, required=True, help="Original anti-physics clip at 24 fps")
    parser.add_argument("--deflicker", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/segoeui.ttf"))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--windows", choices=WINDOWS, nargs="+", default=list(WINDOWS))
    args = parser.parse_args()
    if len(set(args.windows)) != len(args.windows):
        parser.error("Choose each event only once")
    version = digest(args.deflicker)
    args.output.mkdir(parents=True)
    record = dict(film_sha256=digest(args.film), patches=PATCHES, playback_fps=6, windows={})
    with tempfile.TemporaryDirectory(dir=args.output) as path:
        scratch = Path(path)
        for index, name in enumerate(args.windows):
            record["windows"][name] = compare_window(args, name, version, scratch, 10 * index)
        if len({item["study"]["mode"] for item in record["windows"].values()}) != 1:
            raise ValueError("Different contact models in the comparison")
        if len({item["study"]["cinema"] for item in record["windows"].values()}) != 1:
            raise ValueError("Different Cinema binaries in the comparison")
        record["video"] = videos(args, scratch, 10 * len(args.windows))
    publish(args.output / "measurements.json", record)


if __name__ == "__main__":
    main()
