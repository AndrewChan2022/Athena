"""Assess a sealed 38A review edit against its inputs and local visual references."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from validation import candle_extinction
from production.cinematic import (ARCHIVE, ASSETS, BASE, CANDLE, COUNT, FOAM, FPS, MOVIE, PLAN, SHOTS,
                       TOTAL, inventory, render_input, verify_edit)
from production.jobs import digest, publish
from validation.verification import ffmpeg


# Editorial landmarks, not pixel registration or equal physical time.
SAMPLES = {
    "impact": (15, 39, 73),
    "hammer": (26, 33, 41),
    "pencils": (12, 39, 74),
    "splash": (12, 59, 83),
    "bubbles": (12, 48, 82),
    "candle": (22, 37, 55),
    "dawn": (12, 39, 65),
}
REFERENCE = {
    "hammer": (41, 54, 68),
    "pencils": (480, 525, 563),
    "bubbles": (288, 310, 350),
    "dawn": (1405, 1418, 1458),
}
LOOK_SHA = "0807715dab26b88665bea5af7b8ef1567c74d06c65002a761a665c5f1b7847bc"
RGB = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def frames(args, path, indices, width, height):
    if indices != sorted(set(indices)) or not indices:
        raise ValueError("Expected an ordered, distinct frame selection")
    # A long sum of predicates exceeds FFmpeg's expression depth limit
    # when reviewing every frame of a chapter or a complete edit.
    if indices[-1] - indices[0] + 1 == len(indices):
        selection = f"between(n,{indices[0]},{indices[-1]})"
    else:
        selection = "+".join(f"eq(n,{i})" for i in indices)
    filters = (f"select='{selection}',scale={width}:{height}:flags=area:"
               "in_color_matrix=bt709:out_range=full,format=rgb24")
    data = ffmpeg(args, "-i", path, "-map", "0:v:0", "-an", "-vf", filters,
                  "-fps_mode", "passthrough", "-f", "rawvideo", "-")
    if len(data) != len(indices) * width * height * 3:
        raise ValueError(f"Incomplete frame selection in {path}")
    return np.frombuffer(data, np.uint8).reshape(len(indices), height, width, 3)


def appearance(images):
    # Display-referred Rec. 709 codes. These statistics describe framing
    # and light distribution together and are not a photorealism score.
    y = images @ RGB
    low, median, high = np.percentile(y, [10, 50, 90])
    return dict(p10=float(low), median=float(median), p90=float(high),
                shadow_percent=float(100. * np.mean(y < 16.)),
                highlight_percent=float(100. * np.mean(y > 235.)))


def reference_study(args, samples):
    if digest(args.reference) != LOOK_SHA:
        raise ValueError("Wrong reference edition for these frame numbers")
    numbers = sorted(i for group in REFERENCE.values() for i in group)
    images = frames(args, args.reference, numbers, 768, 432)
    by_number = dict(zip(numbers, images, strict=True))
    results = {}
    for name, keys in REFERENCE.items():
        ref = np.stack([by_number[key] for key in keys])
        results[name] = dict(edition_frames=SAMPLES[name], reference_frames=keys,
                             edition=appearance(samples[name]), reference=appearance(ref))
    return dict(sha256=LOOK_SHA, comparisons=results)


def extinction(args, movie):
    if digest(args.footage) != "211984e9f7fa60a4cb03828e7a64a8938d8fb22a4d36372526404303c7def750":
        raise ValueError("Wrong candle recording for this event window")
    offset = COUNT * [shot.name for shot in SHOTS].index("candle")
    indices = list(range(32, 44))
    seq = frames(args, movie, [offset + i for i in indices], 768, 432)
    measured = candle_extinction.measure(np.array(indices) / FPS, seq[:, :290, 250:510])
    filmed = candle_extinction.measure(*candle_extinction.footage(args.footage, args.ffmpeg))
    result = dict(current=measured, reference=filmed, footage_sha256=digest(args.footage))
    candle_extinction.check(result)
    return result


def luma_stream(args, path, count, render=None):
    # Read the actual 8-bit Y plane. No range conversion, frame interpolation
    # or RGB round trip is allowed in the conform comparison.
    if render is None:
        inputs = ["-i", path]
        filters = []
    else:
        inputs, filters = render_input(path, render)
        filters.append("format=yuv420p")
    filters.append("extractplanes=y")
    command = [args.ffmpeg, "-v", "error", "-nostdin", "-xerror", *inputs,
               "-map", "0:v:0", "-an", "-vf", ",".join(filters), "-fps_mode",
               "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    size = 1920 * 1080
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            for index in range(count):
                data = process.stdout.read(size)
                if len(data) != size:
                    raise ValueError(f"Incomplete luma plane at {index} in {path}")
                yield np.frombuffer(data, np.uint8).reshape(1080, 1920)
            if process.stdout.read(1) or process.wait():
                raise ValueError(f"Unexpected video length in {path}")
        finally:
            process.stdout.close()


def legal_to_full():
    values = np.arange(256, dtype=np.float32)
    return np.clip((values - 16.) * (255. / 219.), 0., 255.)


def compare_levels(args, movie, plan=PLAN, *, observe=None):
    lut = legal_to_full()
    report = {}
    streams = {
        ARCHIVE: luma_stream(args, args.assets / ARCHIVE, TOTAL),
        FOAM: luma_stream(args, args.assets / FOAM, COUNT),
        CANDLE: luma_stream(args, args.assets / CANDLE, COUNT),
    }
    edit = luma_stream(args, movie, TOTAL)
    try:
        for shot in SHOTS:
            kind, start = plan[shot.name]
            if kind == "render":
                streams[shot.name] = luma_stream(args, args.work, COUNT, shot.name)
            errors = []
            means = []
            for i in range(COUNT):
                actual = next(edit)
                original = next(streams[ARCHIVE])
                means.append(float(actual.mean()))
                if kind == "render":
                    baseline = next(streams[shot.name])
                    reference = baseline
                elif kind == CANDLE:
                    baseline = next(streams[kind])
                    if not np.array_equal(actual, baseline):
                        raise ValueError(f"Altered candle at {i}")
                    reference = baseline
                else:
                    baseline = original if kind == ARCHIVE else next(streams[kind])
                    reference = lut[baseline]
                errors.append(float(np.mean(np.abs(actual.astype(np.float32) - reference))))
                if observe is not None:
                    observe(shot.name, i, reference, actual)
            if max(errors) > 2.:
                raise ValueError(f"Check range or timing in {shot.name}")
            report[shot.name] = dict(mean_luma=means, source_start=start,
                                     peak_frame_mae=max(errors), average_mae=float(np.mean(errors)))
        for stream in [edit, *streams.values()]:
            if next(stream, None) is not None:
                raise ValueError("Unconsumed source frames")
    finally:
        for stream in [edit, *streams.values()]:
            stream.close()
    return report


def matched_stills(args, movie):
    # Keep rendering and encoding error separate. Existing high-sample
    # controls use the same resolution, pose, camera and shutter settings.
    results = {}
    for chapter, shot in enumerate(SHOTS):
        if PLAN[shot.name][0] != "render":
            continue
        name = f"{shot.name}-039.png"
        control = args.assets / "phase33b" / name
        current = args.work / shot.name / name
        with Image.open(control) as image:
            reference = np.asarray(image, np.float32)
        with Image.open(current) as image:
            native = np.asarray(image, np.float32)
        actual = frames(args, movie, [chapter * COUNT + 39], 1920, 1080)[0]
        if reference.shape != native.shape or native.shape != actual.shape:
            raise ValueError(f"Unmatched control dimensions for {name}")
        result = dict(control_sha256=digest(control))
        for key, left, right in (("vs_384spp", native, reference), ("delivery_vs_png", actual, native)):
            delta = np.abs(left - right)
            result[key] = dict(rgb_mae=float(delta.mean()), rgb_p99=float(np.percentile(delta, 99)),
                               rgb_rmse=float(np.sqrt(np.mean(delta ** 2))))
        results[shot.name] = result
    return results


def load_font(size, bold=False):
    filename = "segoeuib.ttf" if bold else "segoeui.ttf"
    try:
        return ImageFont.truetype(filename, size)
    except OSError:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def sheet(samples, target, *, plan=PLAN, edition="38A"):
    canvas = Image.new("RGB", (1440, 1904), "#101316")
    pen = ImageDraw.Draw(canvas)
    title = load_font(43, True)
    label = load_font(22, True)
    body = load_font(17)
    light = "#f5f1e9"
    muted = "#a6b1bb"
    accent = "#d4ac73"
    pen.text((36, 23), "An Unlikely Morning", fill=light, font=title)
    pen.text((1404, 52), f"PRISM RT     /     {edition}     /     1080p     /     24 fps", font=body, fill=accent, anchor="rm")
    pen.line((36, 98, 1404, 98), fill="#40474c")
    for row, shot in enumerate(SHOTS):
        top = 120 + 250 * row
        pen.text((36, top + 49), f"{row + 1:02}   /   00:{4 * row:02}", fill=accent, font=body)
        pen.text((36, top + 83), shot.title, fill=light, font=label)
        origin = plan[shot.name][0]
        caption = {ARCHIVE: "Phase 30", FOAM: "Phase 36M", CANDLE: "Phase 37D",
                   "render": "New render"}[origin]
        pen.text((36, top + 124), caption, fill=muted, font=body)
        for col, (pixels, index) in enumerate(zip(samples[shot.name], SAMPLES[shot.name], strict=True)):
            left = 228 + 396 * col
            frame = Image.fromarray(pixels).resize((384, 216), Image.Resampling.LANCZOS)
            canvas.paste(frame, (left, top))
            pen.text((left, top + 216), f"f{index:03}", font=body, fill=muted)
    canvas.save(target, quality=94, subsampling=0)


def changes(args, movie):
    """Show the four revised chapters at the same edit frame as Phase 30."""
    chosen = [("hammer", 39), ("bubbles", 48), ("candle", 55), ("dawn", 39)]
    offsets = {shot.name: i * COUNT for i, shot in enumerate(SHOTS)}
    selection = [offsets[name] + i for name, i in chosen]
    old = frames(args, args.assets / ARCHIVE, selection, 960, 540)
    new = frames(args, movie, selection, 960, 540)
    canvas = Image.new("RGB", (1344, 1740), "#101316")
    draw = ImageDraw.Draw(canvas)
    title = load_font(32, True)
    label = load_font(19, True)
    body = load_font(17)
    light = "#f5f1e9"
    muted = "#a6b1bb"
    accent = "#d4ac73"
    draw.text((24, 14), "An Unlikely Morning", font=title, fill=light)
    draw.text((1320, 38), "PRISM RT     /     MATCHED EDIT FRAMES", font=body, fill=accent, anchor="rm")
    draw.line((24, 76, 1320, 76), fill="#40474c")
    for row, (name, index) in enumerate(chosen):
        top = 91 + 410 * row
        shot = SHOTS[offsets[name] // COUNT]
        caption = f"{shot.title}    /    f{index:03}"
        draw.text((24, top), "30    Earlier cut", font=body, fill=muted)
        draw.text((680, top), "38A    Review cut", font=label, fill=accent)
        draw.text((1320, top + 12), caption, font=body, fill=light, anchor="rm")
        for left, source in ((24, old[row]), (680, new[row])):
            canvas.paste(Image.fromarray(source).resize((640, 360), Image.Resampling.LANCZOS), (left, top + 32))
    canvas.save(args.edition / "changes.jpg", quality=95, subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edition", type=Path)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--work", type=Path, default=BASE / "target/phase38")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--footage", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()
    args.width = 1920
    movie = args.edition / MOVIE
    record = verify_edit(args, movie)
    for item in record["sources"]:
        if item["source"] == "render":
            if inventory(args.work / item["shot"], item["shot"]) != item["png"]:
                raise ValueError("Native inputs have changed since assembly")
    indices = [i * COUNT + frame for i, shot in enumerate(SHOTS) for frame in SAMPLES[shot.name]]
    selected = frames(args, movie, indices, 768, 432)
    samples = {shot.name: selected[3 * i:3 * i + 3] for i, shot in enumerate(SHOTS)}
    report = dict(video=record["video"], reference=reference_study(args, samples),
                  extinction=extinction(args, movie), levels=compare_levels(args, movie),
                  matched_stills=matched_stills(args, movie))
    sheet(samples, args.edition / "review.jpg")
    changes(args, movie)
    publish(args.edition / "validation.json", report)


if __name__ == "__main__":
    main()
