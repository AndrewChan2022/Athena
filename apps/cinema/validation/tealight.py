"""Measure the encoded tea light and, optionally, the original camera event."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np


def decode(file, ffmpeg, photographed=False):
    filters = ["scale=768:432", "format=rgb24"]
    if photographed:
        filters.insert(0, r"select=between(n\,360\,480)")
    expected = 121 if photographed else 96
    args = [
        ffmpeg, "-v", "error", "-nostdin", "-i", str(file), "-an",
        "-vf", ",".join(filters), "-fps_mode", "passthrough",
        "-frames:v", str(expected if photographed else expected + 1),
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-"
    ]
    data = subprocess.run(args, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(data, dtype=np.uint8).reshape(expected, 432, 768, 3)


def measure(frames, start, fps):
    # Exclude the wax, glowing wick, bokeh and reflected flame from the crop.
    bright = frames[:, 75:233, 360:445].max(axis=3) > 165
    area = bright.sum(axis=(1, 2))
    dark = np.flatnonzero(area < 85)
    if not len(dark) or dark[0] == 0:
        raise ValueError("No lit-to-dark transition in the measurement window")
    event = int(dark[0])
    gaps = []
    for i, mask in enumerate(bright[:event]):
        rows = np.flatnonzero(mask.sum(axis=1) >= 2)
        if np.any(np.diff(rows) > 2):
            gaps.append(start + i)
    return {
        "first_dark_frame": start + event,
        "extinction_seconds": round((start + event) / fps, 4),
        "frames_with_vertical_gaps": gaps,
        "bright_frames_after_extinction": int(np.count_nonzero(area[event:] >= 85)),
        "transition_area_px": area[max(0, event - 4):event + 1].tolist(),
    }


def shape_error(frames, reference):
    """Compare the lit silhouette at matched times before the draft arrives."""
    indices = np.rint(np.arange(64) * (30000 / 1001) / 24).astype(int)

    def profile(images):
        lit = images[:, 75:235, 350:440].max(axis=3) > 165
        rows = lit.sum(axis=2)
        if np.any(rows.max(axis=1) < 2):
            raise ValueError("Missing flame in the steady interval")
        # Require two bright pixels in a row to reject isolated highlights.
        return (rows >= 2).argmax(axis=1), rows.max(axis=1), lit

    tip, width, mask = profile(frames[:64])
    target_tip, target_width, target = profile(reference[indices])
    overlap = (mask & target).sum(axis=(1, 2)) / (mask | target).sum(axis=(1, 2))
    return {
        "tip_mae_px": round(float(np.abs(tip - target_tip).mean()), 3),
        "width_mae_px": round(float(np.abs(width - target_width).mean()), 3),
        "mean_intersection_over_union": round(float(overlap.mean()), 4),
    }


def detail_error(frames, reference):
    """Follow the photographed tip so both movies use identical moving windows."""
    indices = np.rint(np.arange(64) * (30000 / 1001) / 24).astype(int)
    halo = []
    wick = []
    for i, j in enumerate(indices):
        camera = reference[j]
        diff = np.abs(frames[i].astype(np.int16) - camera).mean(axis=2)
        bright = camera[75:235, 350:440].max(axis=2) > 165
        rows = np.flatnonzero(bright.sum(axis=1) >= 2)
        if not len(rows):
            raise ValueError("Missing reference tip")
        top = rows[0]
        # Exclude the first two pixels outside each bright edge to
        # separate local stray light from a small silhouette displacement.
        sides = []
        centers = []
        for y in rows[rows < top + 46]:
            x = np.flatnonzero(bright[y]) + 350
            centers.append((x[0] + x[-1]) / 2)
            sides.append(diff[y + 75, x[0] - 12:x[0] - 2])
            sides.append(diff[y + 75, x[-1] + 3:x[-1] + 13])
        halo.append(np.mean(sides))
        # Include the blue base and the exposed portion of the wick.
        cx = int(round(np.median(centers)))
        y0 = top + 75 + 49
        wick.append(diff[y0:y0 + 22, cx - 6:cx + 6].mean())
    return {
        "halo": round(float(np.mean(halo)), 3),
        "wick_and_blue_base": round(float(np.mean(wick)), 3),
    }


def smoke_footprint(frames):
    """Projected smoke signal on the warm tea-light set, in square pixels.

    The blue channel separates cool aerosol from the brown background.
    This is a visibility estimate, dependent on lighting and exposure.
    The window excludes the wick, cup and bright disc at upper right.
    """
    if frames.shape != (96, 432, 768, 3):
        raise ValueError("Expected 96 aligned 768 x 432 RGB frames")
    blue = frames[68:96, 110:244, 100:380, 2]
    result = {}
    for threshold in (10, 16, 25, 40):
        mask = blue > threshold
        area = mask.sum(axis=(1, 2))
        upper = mask[:, :80].sum(axis=(1, 2))
        result[str(threshold)] = {
            "area": area.tolist(),
            "upper": upper.tolist(),
            "mean_area": round(float(area.mean()), 2),
            "late_area": round(float(area[-6:].mean()), 2),
            "late_upper": round(float(upper[-6:].mean()), 2),
        }
    return result


def plume_detail(frames):
    """Separate local pixel variation from contrast across broader smoke folds."""
    # Display-space diagnostic only. Fine detail and codec artifacts can
    # contribute too. Exclude the wick and the bright background lamps.
    return smoke_contrast(frames[68:96])


def smoke_contrast(frames):
    patch = frames[:, 120:237, 130:357].astype(np.float32).mean(axis=3)
    center = patch[:, 1:-1, 1:-1]
    neighbors = (patch[:, :-2, 1:-1] + patch[:, 2:, 1:-1]
                 + patch[:, 1:-1, :-2] + patch[:, 1:-1, 2:]) * 0.25
    fine = center - neighbors
    across = patch[:, 8:, :] - patch[:, :-8, :]
    return {
        "pixel_residual_rms": round(float(np.sqrt(np.mean(fine ** 2))), 4),
        "eight_pixel_contrast_rms": round(float(np.sqrt(np.mean(across ** 2))), 4),
    }


def photographic_error(frames, camera):
    """Measure display response away from the flame and the moving plume."""
    # Luma coefficients act on encoded channels. This is an image
    # comparison, not an estimate of the physical illuminance on set.
    def meter(clip, x, y, right, bottom):
        patch = clip[:, y:bottom, x:right].mean(axis=(1, 2))
        return patch @ np.array([0.2126, 0.7152, 0.0722])

    result = {}
    for name, box in [
        ("shadow", (36, 50, 235, 119)),
        ("midtone", (450, 105, 540, 180)),
        ("highlight", (605, 28, 671, 85)),
    ]:
        delta = meter(frames, *box) - meter(camera, *box)
        result[name + "_luma_mae"] = round(float(np.mean(np.abs(delta))), 3)
        result[name + "_recovery_mae"] = round(float(np.mean(np.abs(delta[67:]))), 3)
    # Check the entire tilted silhouette independently of its leftmost edge.
    support = frames[64:67, 155:246, 315:440].max(axis=3) > 165
    target = camera[64:67, 155:246, 315:440].max(axis=3) > 165
    union = (support | target).sum(axis=(1, 2))
    overlap = (support & target).sum(axis=(1, 2)) / np.maximum(union, 1)
    result["gust_overlap"] = round(float(overlap.mean()), 4)
    return result


def event_error(frames, reference):
    """Compare the gust and settling ember separately from the steady flame."""
    indices = np.rint(np.arange(96) * (30000 / 1001) / 24).astype(int)
    camera = reference[indices]
    # Stop above the cup. A percentile is less sensitive to isolated bright
    # samples than the leftmost pixel, especially on the final tilted tip.
    def reach(image):
        lit = image[155:246, 315:440].max(axis=2) > 165
        x = np.nonzero(lit)[1]
        if len(x) < 85:
            return None
        return 315 + int(np.percentile(x, 2))

    def flicker(clip):
        # Second time differences in display space include real motion.
        # Compare their magnitude to the recording rather than assuming zero.
        region = clip[:64, 160:238, 350:440].astype(np.int16)
        return round(float(np.abs(np.diff(region, n=2, axis=0)).mean()), 3)

    edge = [reach(frames[i]) for i in range(64, 67)]
    target = [reach(camera[i]) for i in range(64, 67)]
    # Early extinction is a timing error, not a zero-length flame.
    distance = None
    if None not in edge and None not in target:
        distance = round(float(np.abs(np.subtract(edge, target)).mean()), 3)
    return {
        "gust_edge_x": edge,
        "camera_edge_x": target,
        "gust_edge_mae_px": distance,
        "flame_second_difference": flicker(frames),
        "camera_second_difference": flicker(camera),
    }


def compare(frames, reference):
    # Match by timestamp. Fixed windows are defined on the 768 x 432 camera
    # raster. Keep the last 28 frames for the plume, including faint smoke.
    indices = np.rint(np.arange(96) * (30000 / 1001) / 24).astype(int)
    windows = {
        "whole": (0, 96, 0, 0, 768, 432),
        # Include the halo and the blue base. Stop before the blowout.
        "flame": (0, 64, 350, 150, 440, 235),
        "aluminum": (0, 96, 298, 286, 491, 338),
        "reflection": (0, 96, 283, 371, 564, 432),
        "smoke": (68, 96, 95, 105, 410, 246),
        "gust": (64, 67, 315, 155, 440, 246),
        "ember": (67, 96, 388, 228, 416, 265),
        # Interior strip common to the cup through the final camera drift.
        "wax_after": (67, 96, 319, 260, 480, 271),
    }
    totals = dict.fromkeys(windows, 0)
    for i, j in enumerate(indices):
        error = np.abs(frames[i].astype(np.int16) - reference[j])
        for name, (start, stop, x, y, right, bottom) in windows.items():
            if start <= i < stop:
                totals[name] += float(error[y:bottom, x:right].mean())
    return {
        name: round(total / (windows[name][1] - windows[name][0]), 3)
        for name, total in totals.items()
    }


def still_contrast(path, ffmpeg):
    """Measure one unencoded 768 by 432 RGB still at the movie resolution."""
    command = [
        ffmpeg, "-v", "error", "-nostdin", "-i", str(path), "-frames:v", "1",
        "-vf", "scale=768:432", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"
    ]
    raw = subprocess.run(command, stdout=subprocess.PIPE, check=True).stdout
    return smoke_contrast(np.frombuffer(raw, np.uint8).reshape(1, 432, 768, 3))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("movie", type=Path)
    cli.add_argument("--camera", type=Path, help="Original normal-speed WebM")
    cli.add_argument("--baseline", type=Path, help="Previous 96-frame MP4 for comparison")
    cli.add_argument(
        "--plume-stills", type=Path, nargs=2, metavar=("MOVIE_PNG", "HIGH_PNG"),
        help="Compare two renders of frame 95 before encoding, at different sample counts"
    )
    cli.add_argument("--ffmpeg", default="ffmpeg")
    args = cli.parse_args()
    if args.baseline and not args.camera:
        cli.error("--baseline requires --camera")
    frames = decode(args.movie, args.ffmpeg)
    render = measure(frames, 0, 24)
    # The background patch is away from the smoke and moving highlights.
    patch = frames[:, 20:104, 65:213]
    render["background_std_8bit"] = round(float(patch.std(axis=0).mean()), 3)
    result = {"render": render, "footprint": smoke_footprint(frames)}
    if args.plume_stills:
        movie, high = args.plume_stills
        result["sampling"] = {
            "movie": still_contrast(movie, args.ffmpeg),
            "high": still_contrast(high, args.ffmpeg),
        }
    if args.camera:
        reference = decode(args.camera, args.ffmpeg, photographed=True)
        # Frame 360 defines t=0 for the comparison. Show camera frame numbers
        # relative to this origin so both event times use the same clock.
        result["camera"] = measure(reference[70:91], 70, 30000 / 1001)
        result["mean_absolute_rgb_8bit"] = compare(frames, reference)
        result["event"] = event_error(frames, reference)
        timestamps = np.rint(np.arange(96) * (30000 / 1001) / 24).astype(int)
        result["plume"] = plume_detail(frames)
        aligned = reference[timestamps]
        result["camera_plume"] = plume_detail(aligned)
        result["camera_footprint"] = smoke_footprint(aligned)
        if args.plume_stills:
            result["sampling"]["camera"] = smoke_contrast(aligned[95:96])
        result["photographic"] = photographic_error(frames, aligned)
        result["silhouette"] = shape_error(frames, reference)
        result["detail_rgb_8bit"] = detail_error(frames, reference)
        if args.baseline:
            baseline = decode(args.baseline, args.ffmpeg)
            result["baseline_event"] = event_error(baseline, reference)
            result["baseline_plume"] = plume_detail(baseline)
            result["baseline_footprint"] = smoke_footprint(baseline)
            result["baseline_photographic"] = photographic_error(baseline, aligned)
            result["baseline_silhouette"] = shape_error(baseline, reference)
            result["baseline_detail_rgb_8bit"] = detail_error(baseline, reference)
            result["baseline_mean_absolute_rgb_8bit"] = compare(baseline, reference)
    print(json.dumps(result, indent=4))
    if render["bright_frames_after_extinction"] or not 65 <= render["first_dark_frame"] <= 69:
        raise SystemExit("Check the extinction timing and possible re-ignition")


if __name__ == "__main__":
    main()
