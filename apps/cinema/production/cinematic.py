"""Build or verify the Phase 38 review edit without modifying prior editions."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image

from production.masters import identity, material_inputs
from production.morning import SHOTS
from production.jobs import BASE, BINARY, digest
from validation.verification import ffmpeg, inspect, manifest, seal, verify


ASSETS = BASE.parents[1] / "target/cinema/masters"
ARCHIVE = "phase30/Morning.mp4"
FOAM = "phase36m-foam.mp4"
CANDLE = "phase37d-faint/candle-faint.mp4"
LOCKED = {
    ARCHIVE: "d6fe2a13d6c115d65bbaeefc9c75cdb09812f08aaca9d74fb3b22ac475fe3b18",
    FOAM: "7c1b9ec066e1006e90545c11c668ad32d5fb97f1fabf38b979054ac695a02b16",
    CANDLE: "f3b07eccbfbaa1b06e41eb61a3b388ac890ee1ceb3b04b2c8fe27a5913c367f7",
}
# Reuse the original splash timing. The Phase 32B experiments stay separate.
PLAN = {
    "impact": (ARCHIVE, 0),
    "hammer": ("render", 0),
    "pencils": (ARCHIVE, 192),
    "splash": (ARCHIVE, 288),
    "bubbles": (FOAM, 0),
    "candle": (CANDLE, 0),
    "dawn": ("render", 0),
}
FPS = 24
COUNT = 96
TOTAL = COUNT * len(SHOTS)
TITLE = "An Unlikely Morning"
MOVIE = "Morning-38.mp4"


def chapter_metadata():
    lines = [";FFMETADATA1", f"title={TITLE}"]
    for i, shot in enumerate(SHOTS):
        lines.extend(["[CHAPTER]", "TIMEBASE=1/24", f"START={i * COUNT}",
                      f"END={(i + 1) * COUNT}", f"title={shot.title}"])
    return "\n".join(lines) + "\n"


def check_probe(info, count, full=True, chapters=False, size=(1920, 1080)):
    streams = [s for s in info["streams"] if s["codec_type"] != "data"]
    if len(streams) != 1 or streams[0]["codec_type"] != "video":
        raise ValueError("Expected one silent video track")
    stream = streams[0]
    if (stream["width"], stream["height"], stream["codec_name"]) != (*size, "h264"):
        raise ValueError(f"Expected {size[1]}p AVC")
    if stream["pix_fmt"] not in ("yuv420p", "yuvj420p") or stream["color_space"] != "bt709":
        raise ValueError("Expected 8-bit BT.709 4:2:0")
    if stream["color_range"] != ("pc" if full else "tv"):
        raise ValueError("Incorrect color range")
    if Fraction(stream["avg_frame_rate"]) != FPS or Fraction(stream["duration"]) != count / FPS:
        raise ValueError("Unexpected rate or duration")
    tick = Fraction(stream["time_base"])
    frames = [f for f in info["frames"] if f["media_type"] == "video"]
    if len(frames) != count:
        raise ValueError("Unexpected decoded frame count")
    for i, frame in enumerate(frames):
        if int(frame["best_effort_timestamp"]) * tick != Fraction(i, FPS):
            raise ValueError(f"Uneven timestamp at frame {i}")
        if chapters and i % COUNT == 0 and not frame["key_frame"]:
            raise ValueError(f"Chapter does not start on a key frame at {i}")
    if chapters:
        if len(info["chapters"]) != len(SHOTS):
            raise ValueError("Incorrect chapter count")
        for i, (item, shot) in enumerate(zip(info["chapters"], SHOTS, strict=True)):
            unit = Fraction(item["time_base"])
            limits = (int(item["start"]) * unit, int(item["end"]) * unit)
            if limits != (4 * i, 4 * i + 4) or item["tags"]["title"] != shot.title:
                raise ValueError(f"Chapter mismatch at {shot.name}")
    return stream


def probe(args, path, count, full=True, chapters=False, size=(1920, 1080)):
    fields = ("stream=codec_type,codec_name,width,height,avg_frame_rate,time_base,duration,"
              "pix_fmt,color_space,color_range:frame=media_type,best_effort_timestamp,key_frame:"
              "chapter=start,end,time_base:chapter_tags=title")
    data = subprocess.check_output([
        args.ffprobe, "-v", "error", "-show_entries", fields, "-of", "json", str(path),
    ])
    return check_probe(json.loads(data), count, full, chapters, size)


def check_locked(args):
    for name, expected in LOCKED.items():
        path = args.assets / name
        if digest(path) != expected:
            raise ValueError(f"Changed reference edition: {name}")
        probe(args, path, TOTAL if name == ARCHIVE else COUNT, name == CANDLE)
    verify(args, args.assets / ARCHIVE, TOTAL)


def inventory(folder, name):
    paths = sorted(folder.glob(f"{name}-*.png"))
    if [p.name for p in paths] != [f"{name}-{i:03}.png" for i in range(COUNT)]:
        raise ValueError(f"Missing or extra PNG in {name}")
    result = []
    for path in paths:
        with Image.open(path) as frame:
            if frame.size != (1920, 1080) or frame.mode != "RGB":
                raise ValueError(f"Wrong image format: {path}")
        result.append(digest(path))
    return result


def render_stats(path, name):
    # Detect an incomplete run, wrong sampling or accidental fallback to
    # the legacy low-poly geometry before accepting a new render.
    rows = re.findall(rf"{name}-(\d{{3}})\.png.*?(\d+) spp.*?(\d+) times.*?triangles: (\d+)",
                      path.read_text(encoding="utf8", errors="replace"))
    if len(rows) != COUNT:
        raise ValueError(f"Missing Cinema statistics for {name}")
    counts = []
    for i, row in enumerate(rows):
        index, spp, times, triangles = map(int, row)
        if (index, spp, times) != (i, 128, 4):
            raise ValueError(f"Wrong frame or sampling in {name} at {i}")
        counts.append(triangles)
    if name == "hammer" and not (counts[32] < 70000 < counts[33]):
        raise ValueError("Missing advanced hammer breakup at frame 33")
    if name == "dawn" and min(counts) < 70000:
        raise ValueError("Expected detailed fracture geometry in Dawn")
    return dict(sha256=digest(path), triangles=counts)


def source(args, name):
    kind, start = PLAN[name]
    item = dict(shot=name, source=kind, start=start, count=COUNT)
    if kind == "render":
        item["png"] = inventory(args.work / name, name)
        item["stats"] = render_stats(args.work / (name + ".log"), name)
        item["materials"] = material_inputs(BASE / "assets/studio")
        item["renderer"] = digest(args.cinema)
        item["settings"] = dict(spp=128, shutter_samples=4, angle=180, f_number=4,
                                fracture="advanced", filter="halton-patch",
                                rig="window" if name == "hammer" else "low-key",
                                grade="daylight" if name == "hammer" else "ember")
        if name == "hammer":
            item["cache"] = digest(args.work / "hammer.bin")
    else:
        item["sha256"] = LOCKED[kind]
    return item


def render_input(work, name):
    pattern = work / name / (name + "-%03d.png")
    inputs = ["-framerate", "24", "-start_number", "0", "-i", pattern]
    filters = []
    if name == "impact":
        filters.append("fade=in:0:10")
    elif name == "dawn":
        filters.append("fade=out:80:15")
    filters.extend(["format=gbrp", "zscale=matrixin=gbr:matrix=709:rangein=full:range=full"])
    return inputs, filters


def encode(args, name, output, *, selection=None):
    kind, first = PLAN[name] if selection is None else selection
    if kind == CANDLE:
        raise ValueError("The full-range candle chapter must be copied without re-encoding")
    if kind == "render":
        inputs, filters = render_input(args.work, name)
    else:
        inputs = ["-ss", str(first // FPS), "-i", args.assets / kind]
        filters = ["zscale=rangein=limited:range=full"]
    filters.append("format=yuv420p")
    # Match the candle stream's clock, high profile and B-frame policy.
    # Recheck decoded hashes after stream copy across the chapter cuts.
    ffmpeg(args, *inputs, "-map", "0:v:0", "-map_chapters", "-1", "-map_metadata", "-1",
           "-vf", ",".join(filters), "-frames:v", str(COUNT), "-fps_mode", "passthrough",
           "-an", "-c:v", "libx264", "-preset", "medium", "-profile:v", "high",
           "-crf", "10", "-bf", "0", "-color_range", "pc", "-colorspace", "bt709",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-video_track_timescale", "12288",
           output)


def check_package(args, movie, count, spec=None):
    record = manifest(movie)
    if spec is not None and record["spec"] != spec:
        raise ValueError("Chapter recipe mismatch")
    if digest(movie) != record["video"] or digest(movie.with_suffix(".framemd5")) != record["baseline"]:
        raise ValueError("Changed movie or baseline")
    frames = verify(args, movie, count)
    if frames != record["frames"]:
        raise ValueError("Changed frame order")
    return record


def chapter(args, name, item):
    if name == "candle":
        return args.assets / CANDLE
    spec = dict(source=item, pipeline=digest(Path(__file__)), encoder=digest(args.ffmpeg))
    cache = args.work / "conform" / name
    target = cache / identity(spec)
    movie = target / "clip.mp4"
    if target.exists():
        check_package(args, movie, COUNT, spec)
        return movie
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as temp:
        stage = Path(temp) / "chapter"
        stage.mkdir()
        clip = stage / movie.name
        encode(args, name, clip, selection=(item["source"], item["start"]))
        probe(args, clip, COUNT)
        seal(args, clip, spec, [item])
        stage.rename(target)
    return movie


def verify_edit(args, movie, *, plan=PLAN, edition="38A"):
    record = check_package(args, movie, TOTAL)
    if record["spec"]["edition"] != edition:
        raise ValueError("Unexpected edit version")
    probe(args, movie, TOTAL, chapters=True)
    sources = record["sources"]
    if len(sources) != len(SHOTS):
        raise ValueError("Wrong number of chapter records")
    for i, (shot, item) in enumerate(zip(SHOTS, sources, strict=True)):
        kind, first = plan[shot.name]
        if (item["shot"], item["source"], item["start"], item["count"]) != (shot.name, kind, first, COUNT):
            raise ValueError(f"Unexpected source at {shot.name}")
        if kind == CANDLE and item["clip"] != LOCKED[CANDLE]:
            raise ValueError("Candle edition was re-encoded")
        if kind in LOCKED and item["sha256"] != LOCKED[kind]:
            raise ValueError(f"Unexpected source digest at {shot.name}")
        if kind == "render" and (len(item["png"]) != COUNT or len(item["stats"]["triangles"]) != COUNT):
            raise ValueError("Incomplete native render")
        segment = record["frames"][i * COUNT:(i + 1) * COUNT]
        if identity(segment) != item["decoded"]:
            raise ValueError(f"Chapter digest mismatch at {shot.name}")
    return record


def build(args, *, plan=PLAN, edition="38A", movie_name=MOVIE, make_source=source):
    output = args.output
    if output.exists():
        raise FileExistsError(f"Choose a new directory for this edition: {output}")
    check_locked(args)
    entries = []
    frames = []
    clips = []
    for shot in SHOTS:
        item = make_source(args, shot.name)
        clip = chapter(args, shot.name, item)
        if shot.name == "candle":
            _, hashes = inspect(args, clip, COUNT)
        else:
            hashes = manifest(clip)["frames"]
        entries.append(dict(item, decoded=identity(hashes), clip=digest(clip)))
        clips.append(clip)
        frames.extend(hashes)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp)
        listing = folder / "shots.txt"
        lines = []
        for clip in clips:
            path = clip.resolve().as_posix().replace("'", "'\\''")
            lines.append(f"file '{path}'")
        listing.write_text("\n".join(lines) + "\n", encoding="utf8")
        chapters = folder / "chapters.txt"
        chapters.write_text(chapter_metadata(), encoding="utf8")
        stage = folder / "review"
        stage.mkdir()
        movie = stage / movie_name
        ffmpeg(args, "-safe", "0", "-f", "concat", "-i", listing, "-i", chapters,
               "-map", "0:v:0", "-map_metadata", "1", "-map_chapters", "1",
               "-an", "-c:v", "copy", "-movflags", "+faststart", movie)
        seal(args, movie, dict(width=1920, fps=FPS, edition=edition, encoder=digest(args.ffmpeg)),
             entries, frames)
        verify_edit(args, movie, plan=plan, edition=edition)
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify", "prepare"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--work", type=Path, default=BASE / "target/phase38")
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--cinema", type=Path, default=BINARY)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()
    args.width = 1920
    args.ffmpeg = Path(shutil.which(args.ffmpeg) or args.ffmpeg)
    if args.action == "verify":
        verify_edit(args, args.output / MOVIE)
    elif args.action == "prepare":
        check_locked(args)
        for name, (kind, _) in PLAN.items():
            if kind != "render" or (args.work / name / f"{name}-095.png").is_file():
                chapter(args, name, source(args, name))
    else:
        build(args)
    print(f"{args.action} succeeded")


if __name__ == "__main__":
    main()
