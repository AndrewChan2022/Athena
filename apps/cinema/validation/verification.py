"""Separate creation of immutable chapter baselines from read-only verification."""
from dataclasses import replace
import json
import re
import subprocess

from production.masters import identity
from production.jobs import digest, publish


def ffmpeg(args, *command):
    return subprocess.run([args.ffmpeg, "-nostdin", "-v", "error", "-xerror", *command],
                          check=True, stdout=subprocess.PIPE).stdout


def ordered(data, width, count):
    size = f"#dimensions 0: {width}x{width * 9 // 16}".encode()
    lines = data.splitlines()
    if b"#tb 0: 1/24" not in lines or size not in lines:
        raise ValueError("Invalid dimensions or clock")
    hashes = []
    for line in lines:
        if line.startswith(b"#"):
            continue
        fields = line.split(b",")
        index = len(hashes)
        if len(fields) != 6 or list(map(int, fields[:5])) != [0, index, index, 1, width ** 2 * 27 // 32]:
            raise ValueError(f"Bad frame size, index or duration at {index}")
        value = fields[5].strip().decode("ascii")
        if not re.fullmatch("[0-9a-f]{32}", value):
            raise ValueError(f"Bad frame digest at {index}")
        if hashes and value == hashes[-1]:
            raise ValueError(f"Duplicate frame at {index}")
        hashes.append(value)
    if len(hashes) != count:
        raise ValueError(f"Expected {count} frames, got {len(hashes)}")
    return hashes


def inspect(args, movie, count):
    data = ffmpeg(args, "-i", movie, "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "framemd5", "-")
    return data, ordered(data, args.width, count)


def verify(args, movie, count):
    expected = ordered(movie.with_suffix(".framemd5").read_bytes(), args.width, count)
    _, actual = inspect(args, movie, count)
    if actual != expected:
        raise ValueError(f"Decoded frames differ from saved hashes in {movie}")
    return actual


def seal(args, movie, spec, sources, expected=None):
    # Called only in a private staging directory. Publish by renaming that directory.
    count = len(expected) if expected is not None else 96
    data, hashes = inspect(args, movie, count)
    if expected is not None and hashes != expected:
        raise ValueError("Assembled movie differs from the ordered chapter frames")
    baseline = movie.with_suffix(".framemd5")
    with baseline.open("xb") as stream:
        stream.write(data)
    payload = dict(version=2, spec=spec, sources=sources, video=digest(movie),
                   baseline=digest(baseline), frames=hashes)
    publish(movie.with_suffix(".json"), dict(payload=payload, checksum=identity(payload)))


def manifest(movie):
    record = json.loads(movie.with_suffix(".json").read_text("utf8"))
    data = record["payload"]
    if data["version"] != 2 or record["checksum"] != identity(data):
        raise ValueError(f"Damaged manifest in {movie.parent}")
    return data


def validate(args, movie, shot, edition):
    if movie.with_suffix(".json").is_file():
        data = manifest(movie)
        spec = data["spec"]
        job = spec["job"]
        if (job["shot"] != shot.name or job["width"] != args.width or spec["edition"] != edition
                or spec["master"] != identity(job) or len(data["sources"]) != job["fps"] * 4):
            raise ValueError(f"Wrong shot, resolution or edition in {movie.parent}")
        if data["video"] != digest(movie) or data["baseline"] != digest(movie.with_suffix(".framemd5")):
            raise ValueError(f"Changed chapter or checksum file in {movie.parent}")
        hashes = verify(args, movie, 96)
        if hashes != data["frames"]:
            raise ValueError("Ordered chapter hashes differ from manifest")
        return hashes
    # Phase 30 only recorded the shot descriptor and decoded frames. Never
    # upgrade these editions to trusted raw sources or rewrite their stamps.
    original = shot
    if shot.name == "bubbles":
        original = replace(shot, rig="panorama", filter="interference")
    stamp = movie.with_name("verified.txt").read_text("utf8")
    prefix = f"({original!r}, {args.width}, "
    if not stamp.startswith(prefix) or not stamp.endswith("])"):
        raise ValueError(f"Wrong legacy shot or width in {movie.parent}")
    return verify(args, movie, 96)
