"""Render resumable 38D masters, develop the four revised shots and seal a 1080p edit."""
from argparse import ArgumentParser, Namespace
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from production import cinematic
from production.cinematic import ASSETS, COUNT
from production.masters import configuration, develop, identity, inventory, master_root, open_sequence
from production.jobs import BASE, BINARY, digest, exclusive, publish
from validation.set_review import NEW


MOVIE = "Morning-38D.mp4"
REVISED = {shot.name: shot for shot in NEW}
PLAN = {name: ("render", 0) if name in REVISED else source for name, source in cinematic.PLAN.items()}
# Trim the extra lit tabletop after the hammer cut. Leave the raw master unchanged.
GRADE_EV = {"pencils": -0.06}


def options(args):
    return Namespace(output=args.work, cinema=args.cinema, width=1920, channels="beauty",
                     reserve_mib=3072)


def render(args, shot):
    job = configuration(args, shot)
    with exclusive(master_root(args, job)):
        sequence = open_sequence(args, job, resume=True)
        sequence.resume(shot.name, 0, COUNT)
        sequence.verify([shot.name], 0, COUNT)


def validate_render(item):
    name = item["shot"]
    shot = REVISED[name]
    job = item["job"]
    expected = (name, 1920, 24, shot.spp, 8, 180, "beauty", shot.filter, shot.solver)
    actual = tuple(job[key] for key in ("shot", "width", "fps", "samples", "times", "angle",
                                        "channels", "mode", "solver"))
    if actual != expected or item["master"] != identity(job):
        raise ValueError(f"Wrong production master for {name}")
    env = job["environment"]
    if (env.get("PRISM_SET") != "morning" or env.get("PRISM_RIG") != shot.rig
            or env.get("PRISM_GRADE") != "off" or not job["assets"].get("PRISM_MATERIALS")
            or (shot.advanced_fracture and env.get("PRISM_FRACTURE") != "advanced")):
        raise ValueError(f"Wrong scene for {name}")
    if item["grade"] != shot.grade or item["grade_ev"] != GRADE_EV.get(name):
        raise ValueError(f"Wrong grade for {name}")
    if len(item["png"]) != COUNT or len(set(item["png"])) != COUNT:
        raise ValueError(f"Missing or repeated developed frames for {name}")
    if len(item["linear"]) != COUNT or len(set(item["linear"])) != COUNT:
        raise ValueError(f"Missing or repeated linear frames for {name}")
    stats = item["stats"]
    counts = stats["triangles"]
    if len(counts) != COUNT or min(counts) <= 0 or stats["times"] != [8] * COUNT:
        raise ValueError(f"Incomplete production statistics for {name}")
    if name == "hammer" and counts[33] - counts[32] < 50000:
        raise ValueError("Missing hammer fracture at frame 33")
    if name == "dawn" and min(counts) < 70000:
        raise ValueError("Missing advanced Dawn geometry")


def prepare(args, shot):
    """Use the immutable, ungraded sources even when only the display grade changes."""
    settings = options(args)
    name = shot.name
    job = configuration(settings, shot)
    root = master_root(settings, job)
    with exclusive(root):
        sequence = open_sequence(settings, job, resume=False)
        rows = inventory(sequence)
        profiles = []
        for row in rows:
            path = root / "checkpoints" / (row["stem"] + ".json")
            profiles.append(json.loads(path.read_text("utf8"))["profile"])
    stats = dict(triangles=[p["triangles"] for p in profiles],
                 times=[p["shutter_times"] for p in profiles],
                 wall_ms=[p["wall_ms"] for p in profiles],
                 gpu_peak_bytes=max(p["gpu_dedicated_bytes"] for p in profiles))
    item = dict(shot=name, source="render", start=0, count=COUNT, job=job, master=identity(job),
                linear=[row["files"]["exr"]["sha256"] for row in rows],
                exposures=[row["exposure"] for row in rows], stats=stats,
                grade=shot.grade, grade_ev=GRADE_EV.get(name))
    if shot.solver == "cache":
        item["cache"] = digest(root / "cache" / (name + ".bin"))
    # Pin the development to the exact EXRs, exposure sequence and developer.
    folder = args.work / name
    with exclusive(args.work / "development" / name):
        if not folder.exists():
            with TemporaryDirectory(dir=args.work) as temp:
                stage = Path(temp)
                develop(settings, job, stage, shot.grade, expected=rows, grade_ev=item["grade_ev"])
                frames = stage / "frames"
                item["png"] = cinematic.inventory(frames, name)
                validate_render(item)
                publish(frames / "source.json", item)
                frames.rename(folder)
        else:
            item["png"] = cinematic.inventory(folder, name)
            if json.loads((folder / "source.json").read_text("utf8")) != item:
                raise ValueError(f"Changed development inputs or PNG files at {folder}")
            validate_render(item)
    return item


def source(args, name):
    if name in REVISED:
        return prepare(args, REVISED[name])
    return cinematic.source(args, name)


def verify(args, movie):
    record = cinematic.verify_edit(args, movie, plan=PLAN, edition="38D")
    for item in record["sources"]:
        if item["source"] == "render":
            validate_render(item)
    return record


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("render", "prepare", "build", "verify", "audit"))
    parser.add_argument("output", type=Path, nargs="?", default=ASSETS / "phase38d")
    parser.add_argument("--work", type=Path, default=BASE / "target/phase38d")
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--cinema", type=Path, default=BINARY)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--footage", type=Path)
    args = parser.parse_args()
    args.width = 1920
    args.ffmpeg = Path(shutil.which(args.ffmpeg) or args.ffmpeg)
    if args.action == "render":
        for shot in NEW:
            render(options(args), shot)
    elif args.action == "prepare":
        cinematic.check_locked(args)
        for name in PLAN:
            if name in REVISED:
                settings = options(args)
                root = master_root(settings, configuration(settings, REVISED[name]))
                if not (root / "checkpoints" / f"{name}-095.json").is_file():
                    continue
            cinematic.chapter(args, name, source(args, name))
    elif args.action == "build":
        cinematic.build(args, plan=PLAN, edition="38D", movie_name=MOVIE, make_source=source)
    else:
        movie = args.output / MOVIE
        record = verify(args, movie)
        if args.action == "audit":
            from validation.production_audit import audit
            audit(args, movie, record, PLAN)
    print(f"38D {args.action} succeeded")


if __name__ == "__main__":
    main()
