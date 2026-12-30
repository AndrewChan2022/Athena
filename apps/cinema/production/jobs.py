"""Render or verify a resumable, native-resolution Prism RT film."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from production.assemble import SHOTS
from production.memory import Memory
from production.master import decode_frames, encode

BASE = Path(__file__).resolve().parents[1]
BINARY = Path(os.environ.get("CARGO_TARGET_DIR", BASE.parents[1] / "target")) / "release" / ("cinema.exe" if os.name == "nt" else "cinema")
ROOT = BASE.parents[1] / "runs/Impulse/Prism-1080p"
MIB = 1024**2
STOPS = dict(hammer=1.4, pencils=1.4, splash=1.25)


def digest(path):
    with path.open("rb") as file:
        checksum = hashlib.sha256()
        for block in iter(lambda: file.read(MIB), b""):
            checksum.update(block)
        return checksum.hexdigest()


def publish(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf8")
    pending.replace(path)


@contextmanager
def exclusive(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".production.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def environment(settings=None):
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("PRISM_")}
    env.update(settings or {})
    return env


def initialize(options):
    root = options.root
    path = root / "production.json"
    previous = json.loads(path.read_text("utf8")) if path.exists() else None
    if options.action != "render":
        if not previous:
            raise FileNotFoundError(path)
        return previous
    job = dict(version=1, binary=digest(options.cinema), width=options.width, fps=24,
               samples=options.samples, times=options.times, angle=options.angle,
               mode="spatial", channels=options.channels, space=options.space,
               stops={name: STOPS.get(name, 2.0) for name in SHOTS}, liquid="flip")
    return prepare(root, job, previous)


def prepare(root, job, previous):
    path = root / "production.json"
    if previous != job:
        if previous is not None or any(p.name != ".production.lock" for p in root.iterdir()):
            raise ValueError("Different render settings, binary or unrelated files. Choose a fresh --root.")
        publish(path, job)
    for folder in ("frames", "checkpoints", "cache"):
        (root / folder).mkdir(exist_ok=True)
    return job


METRICS = {
    "prepare_ms", "accel_ms", "transport_ms", "film_ms", "filter_ms", "io_ms", "wall_ms",
    "exposure", "shutter_times", "triangles", "allocated_bytes", "reserved_bytes",
    "readback_bytes", "rss_bytes", "gpu_dedicated_bytes",
}


class Sequence:
    def __init__(self, root, job, reserve, cinema):
        self.cinema = cinema
        self.root = root
        self.job = job
        self.key = digest(root / "production.json")
        self.suffixes = ("png",) if job["channels"] == "none" else ("png", "exr")
        self.reserve = reserve * MIB

    def budget(self, extra):
        if shutil.disk_usage(self.root).free < self.reserve + extra:
            raise OSError("Storage reserve reached. Free space and rerun the same job.")

    def check(self, stem):
        try:
            record = json.loads((self.root / "checkpoints" / f"{stem}.json").read_text("utf8"))
            if record["job"] != self.key or record["stem"] != stem:
                return None
            if not isinstance(record["profile"], dict) or record["profile"].keys() != METRICS:
                return None
            exposure = record["profile"]["exposure"]
            if (record["profile"]["shutter_times"] != self.job["times"]
                    or not math.isfinite(exposure) or exposure <= 0):
                return None
            for suffix in self.suffixes:
                path = self.root / "frames" / f"{stem}.{suffix}"
                info = record["files"][suffix]
                if path.stat().st_size != info["bytes"] or digest(path) != info["sha256"]:
                    return None
            return record
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            return None

    def commit(self, stage, stem, profile):
        if (profile.keys() != METRICS or profile["shutter_times"] != self.job["times"]
                or not math.isfinite(profile["exposure"]) or profile["exposure"] <= 0):
            raise ValueError("Incomplete or incompatible renderer telemetry")
        files = {}
        width = self.job["width"]
        for suffix in self.suffixes:
            path = stage / f"{stem}.{suffix}"
            with path.open("rb") as stream:
                header = stream.read(24)
            if suffix == "png":
                if (header[:8] != b"\x89PNG\r\n\x1a\n" or
                        header[16:24] != struct.pack(">II", width, width * 9 // 16)):
                    raise ValueError(f"Invalid PNG {path}")
            elif header[:4] != b"\x76\x2f\x31\x01":
                raise ValueError(f"Invalid EXR {path}")
            files[suffix] = dict(bytes=path.stat().st_size, sha256=digest(path))
        for suffix in self.suffixes:
            path = stage / f"{stem}.{suffix}"
            path.replace(self.root / "frames" / path.name)
        record = dict(job=self.key, stem=stem, profile=profile, files=files)
        publish(self.root / "checkpoints" / f"{stem}.json", record)
        print(f"{stem}  {profile['wall_ms']} ms", flush=True)

    def bake(self, shot, stage):
        cache = self.root / "cache" / f"{shot}.bin"
        stamp = cache.with_suffix(".sha256")
        if cache.exists() and stamp.exists() and digest(cache) == stamp.read_text("ascii"):
            return cache
        pending = stage / cache.name
        subprocess.run([self.cinema, "bake", shot, pending], env=environment(), check=True)
        pending.replace(cache)
        stamp.write_text(digest(cache), encoding="ascii")
        return cache

    def render(self, shot, first, end, stage):
        job = self.job
        if digest(self.cinema) != job["binary"]:
            raise ValueError("The renderer changed during production")
        # Full EXR motion vectors depend on the previous frame. Keep it private.
        start = first - 1 if first and job["channels"] == "full" else first
        frames = [f"{start}..{end}", str(job["width"]), str(job["samples"]), stage]
        lens = [str(job["angle"]), str(job["stops"][shot]), "auto"]
        env = dict(environment(job.get("environment")), PRISM_SHUTTER_TIMES=str(job["times"]),
                   PRISM_PROFILE="1", PRISM_EXR_SPACE=job["space"])
        env.pop("PRISM_EXR_CHANNELS", None)
        if job["channels"] != "none":
            env["PRISM_EXR_CHANNELS"] = job["channels"]
        bytes_per_pixel = {"none": 4, "beauty": 10, "composite": 90, "full": 180}
        estimate = job["width"]**2 * 9 // 16 * bytes_per_pixel[job["channels"]] + MIB
        self.budget(estimate * 2 + 64 * MIB)
        if shot in ("hammer", "pencils"):
            command = ["path", self.bake(shot, stage), *frames, *lens, job["mode"]]
        else:
            command = ["study", shot, *frames, job["mode"], *lens]
            if "solver" in job:
                command.append(job["solver"])
                if job["fps"] != 24:
                    command.append(str(job["fps"]))
            elif shot == "splash":
                command.extend([job["liquid"], str(job["fps"])])
        print(f"Rendering {shot} {first}..{end}", flush=True)
        current = start
        with subprocess.Popen([self.cinema, *command], env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf8",
                              errors="replace") as process, Memory(process.pid) as memory:
            try:
                for line in process.stdout:
                    if not line.startswith("profile "):
                        if " spp " not in line:
                            print(line.rstrip(), flush=True)
                        continue
                    fields = dict(pair.split("=") for pair in line.split()[1:])
                    if int(fields.pop("frame")) != current or current >= end:
                        raise RuntimeError("Unexpected frame in cinema output")
                    if current >= first:
                        profile = {key: float(value) if key.endswith("_ms") or key == "exposure"
                                   else int(value) for key, value in fields.items()}
                        profile["rss_bytes"] = memory.resident()
                        profile["gpu_dedicated_bytes"] = memory.dedicated()
                        self.commit(stage, f"{shot}-{current:03}", profile)
                    current += 1
                    if current < end:
                        self.budget(estimate * 2)
                if process.wait() or current != end:
                    raise RuntimeError(f"Interrupted {shot} at {current}. Rerun to resume.")
            finally:
                if process.poll() is None:
                    process.kill()

    def resume(self, shot, first, end):
        missing = None
        for frame in range(first, end + 1):
            if frame < end and not self.check(f"{shot}-{frame:03}"):
                if missing is None:
                    missing = frame
            elif missing is not None:
                with tempfile.TemporaryDirectory(dir=self.root, prefix="stage-") as stage:
                    self.render(shot, missing, frame, Path(stage))
                missing = None

    def verify(self, shots, first, end):
        rows = []
        for shot in shots:
            for frame in range(first, end):
                stem = f"{shot}-{frame:03}"
                record = self.check(stem)
                if not record:
                    raise ValueError(f"Missing or damaged {stem}. Rerun render.")
                sizes = {key + "_bytes": item["bytes"] for key, item in record["files"].items()}
                rows.append(dict(shot=shot, frame=frame, **record["profile"], **sizes))
        report = "frames.csv" if len(rows) == 672 else "selection.csv"
        with (self.root / report).open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Verified {len(rows)} frames. Wrote {report}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("render", "verify", "assemble"))
    parser.add_argument("--cinema", type=Path, default=BINARY)
    parser.add_argument("--decode", action="store_true", help="also decode all selected frames with FFmpeg")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe")
    parser.add_argument("--fonts", type=Path, default=Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--shots", nargs="+", choices=SHOTS, default=SHOTS)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--end", type=int, default=96)
    parser.add_argument("--reserve-mib", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--times", type=int, default=8)
    parser.add_argument("--angle", type=float, default=180)
    parser.add_argument("--channels", choices=("none", "beauty", "composite", "full"), default="beauty")
    parser.add_argument("--space", choices=("srgb", "acescg"), default="acescg")
    args = parser.parse_args()
    if not 0 <= args.first < args.end <= 96 or args.reserve_mib < 0:
        parser.error("Invalid frame range or disk reserve")
    if not 160 <= args.width <= 7680 or args.width % 16:
        parser.error("Width must be a multiple of 16 between 160 and 7680")
    if (not 0 < args.angle <= 360 or not 2 <= args.times <= 16
            or not 1 <= args.samples <= 2**24 or args.samples % args.times):
        parser.error("Use 2..16 shutter times, matching sample count and angle in (0,360]")
    if len(set(args.shots)) != len(args.shots):
        parser.error("Duplicate shots")
    if args.action == "assemble" and (args.first != 0 or args.end != 96 or tuple(args.shots) != SHOTS):
        parser.error("Assembly requires the full frame range and all seven shots in order")
    args.root = args.root.resolve()
    with exclusive(args.root):
        job = initialize(args)
        sequence = Sequence(args.root, job, args.reserve_mib, args.cinema.resolve())
        if args.action == "render":
            for shot in args.shots:
                sequence.resume(shot, args.first, args.end)
        sequence.verify(args.shots, args.first, args.end)
        if args.decode:
            decode_frames(args.root, args.ffmpeg, args.shots, args.first, args.end, sequence.suffixes)
        if args.action == "assemble":
            if job["width"] != 1920 or job["fps"] != 24:
                parser.error("Assembly requires a native 1920x1080, 24 fps production")
            sequence.budget(256 * MIB)
            exe = Path(args.ffmpeg)
            probe = args.ffprobe or exe.with_name("ffprobe" + exe.suffix)
            encode(args.root, exe, probe, args.fonts)


if __name__ == "__main__":
    main()
