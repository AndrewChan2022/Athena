"""Render the silent seven-shot Prism edit with Cinema and FFmpeg. Python 3.10+."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import shutil
import subprocess
import tempfile

from production.masters import configuration, develop, identity, inventory, master_root, open_sequence
from production.jobs import digest, exclusive
from validation.verification import ffmpeg, manifest, seal, validate, verify


@dataclass(frozen=True)
class Shot:
    name: str
    title: str
    spp: int
    times: int
    angle: int
    rig: str
    grade: str
    solver: str = "cpu"
    filter: str = "halton-patch"
    advanced_fracture: bool = False
    morning_set: bool = False

    @property
    def rate(self):
        return 48 if self.solver == "flip" else 24


SHOTS = [
    Shot("impact", "Suspended", 384, 8, 180, "window", "daylight"),
    Shot("hammer", "Unbroken", 384, 8, 180, "window", "daylight", "cache"),
    Shot("pencils", "Soft lead", 384, 8, 180, "window", "daylight", "cache"),
    Shot("splash", "After the drop", 348, 29, 270, "original", "neutral", "flip", "spatial"),
    Shot("bubbles", "Breath", 768, 6, 150, "kitchen", "pearl", "soap", "interior"),
    Shot("candle", "Last light", 512, 4, 150, "low-key", "ember", "combustion"),
    Shot("dawn", "Dawn", 768, 8, 180, "low-key", "ember"),
]


def tabletop_shots(shots, keep):
    selected = [shot.name for shot in shots if shot.name in ("hammer", "pencils") and shot.name not in keep]
    if not selected:
        raise ValueError("--tabletop requires at least one unpinned hammer or pencils shot")
    return [replace(shot, rig="tabletop") if shot.name in selected else shot for shot in shots]


def cinematic_lighting(shots, keep, *, with_set=False):
    grades = {"hammer": "hammer-daylight", "pencils": "pencil-daylight", "dawn": "twilight"}
    if with_set:
        grades["impact"] = "hammer-daylight"
    selected = []
    for shot in shots:
        if shot.name in grades and shot.name not in keep:
            rig = "twilight" if shot.name == "dawn" else "tabletop"
            shot = replace(shot, rig=rig, grade=grades[shot.name], morning_set=with_set,
                           advanced_fracture=shot.name in ("hammer", "dawn"))
        selected.append(shot)
    if selected == shots:
        if with_set:
            raise ValueError("--morning-set requires an unpinned impact, hammer, pencils or dawn chapter")
        raise ValueError("--cinematic-lighting requires an unpinned hammer, pencils or dawn chapter")
    return selected


def morning_set(shots, keep):
    return cinematic_lighting(shots, keep, with_set=True)


def resolve(args, shot, folder):
    raw = folder / "frames"
    if shot.solver != "flip":
        return raw
    resolved = folder / "resolved"
    mode = "--geometry-finish" if getattr(args, "geometry_temporal", False) else "--overlap"
    subprocess.run([args.deflicker, raw, resolved, shot.name, "96", mode], check=True)
    return resolved


def encode(args, shot, frames, movie):
    filters = []
    if shot.name == SHOTS[0].name:
        filters.append("fade=in:0:10")
    if shot.name == SHOTS[-1].name:
        filters.append("fade=out:80:15")
    filters.extend(["scale=out_color_matrix=bt709:out_range=tv", "format=yuv420p"])
    ffmpeg(args, "-framerate", "24", "-i", frames / (shot.name + "-%03d.png"),
           "-vf", ",".join(filters), "-r", "24", "-an", "-c:v", "libx264", "-crf", "13",
           "-preset", "medium", "-colorspace", "bt709", "-color_primaries", "bt709",
           "-color_trc", "bt709", "-video_track_timescale", "24000", movie)


def encoder(args):
    path = shutil.which(str(args.ffmpeg))
    if not path:
        raise FileNotFoundError(args.ffmpeg)
    return dict(binary=digest(Path(path)), codec="libx264", crf=13, preset="medium", fps=24,
                pipeline={name: digest(Path(__file__).resolve().parents[1] / source)
                          for name, source in (
                              ("morning", "production/morning.py"),
                              ("masters", "production/masters.py"),
                              ("production", "production/jobs.py"),
                              ("verification", "validation/verification.py"),
                          )})


def next_edition(base):
    return 1 + max((int(p.name) for p in base.iterdir() if p.name.isdecimal()), default=0)


def source_edition(args, shot, job):
    if shot.solver != "flip" or not args.refilter_splash:
        return None, None
    number = args.refilter_splash
    movie = args.output / shot.name / str(number) / "clip.mp4"
    validate(args, movie, shot, number)
    if not movie.with_suffix(".json").exists():
        raise ValueError("Legacy splash lacks an inventory of linear inputs. Render a new master.")
    data = manifest(movie)
    if data["spec"]["job"] != job:
        raise ValueError("Requested splash has different render settings")
    return dict(edition=number, checksum=identity(data)), data["sources"]


def chapter(args, shot):
    base = args.output / shot.name
    if shot.name in args.keep:
        edition = args.keep[shot.name]
        movie = base / str(edition) / "clip.mp4"
        validate(args, movie, shot, edition)
        return movie
    job = configuration(args, shot)
    source, expected = source_edition(args, shot, job)
    grade = args.look.get(shot.name, shot.grade)
    options = dict(job=job, master=identity(job), grade=grade, encoder=encoder(args), source=source)
    if shot.solver == "flip":
        filter_key = "geometry_temporal" if getattr(args, "geometry_temporal", False) else "overlap"
        options[filter_key] = digest(args.deflicker)
    if getattr(args, "film_temporal", False):
        options["film_temporal"] = digest(args.deflicker)
    base.mkdir(exist_ok=True)
    for existing in sorted(base.glob("*/clip.json")):
        if not existing.parent.name.isdecimal():
            continue
        number = int(existing.parent.name)
        movie = existing.with_suffix(".mp4")
        if manifest(movie)["spec"] == dict(options, edition=number):
            validate(args, movie, shot, number)
            # Automatic reuse promises both a chapter and a recoverable master.
            # Explicit --keep above allows archived clips without local EXRs.
            with exclusive(master_root(args, job)):
                sequence = open_sequence(args, job, resume=expected is None)
                if expected is None:
                    sequence.resume(shot.name, 0, shot.rate * 4)
                current = inventory(sequence)
                if expected is not None and current != expected:
                    raise ValueError("Source master differs from the published edition")
                if current == manifest(movie)["sources"]:
                    return movie
                # Repaired FLIP frames can differ by roundoff. A different
                # master needs a fresh edition and must retain the old evidence.
    edition = next_edition(base)
    target = base / str(edition)
    with tempfile.TemporaryDirectory(dir=base, prefix=".stage-") as private:
        stage = Path(private)
        rows = develop(args, job, stage, grade, expected)
        movie = stage / "clip.mp4"
        encode(args, shot, resolve(args, shot, stage), movie)
        if configuration(args, shot) != job or encoder(args) != options["encoder"]:
            raise ValueError("Render or encode inputs changed during publication")
        if shot.solver == "flip" and digest(args.deflicker) != options[filter_key]:
            raise ValueError("Filter changed during publication")
        if "film_temporal" in options and digest(args.deflicker) != options["film_temporal"]:
            raise ValueError("Film filter changed during publication")
        seal(args, movie, dict(options, edition=edition), rows)
        # Keep only the verified chapter and its records. All display frames
        # can be developed again from the shared linear master.
        published = stage / "published"
        published.mkdir()
        for suffix in (".mp4", ".json", ".framemd5"):
            movie.with_suffix(suffix).replace(published / ("clip" + suffix))
        published.rename(target)
    return target / "clip.mp4"


def assemble(args, clips):
    expected = []
    provenance = []
    if len(clips) != len(SHOTS):
        raise ValueError("Incomplete edit")
    for shot, clip in zip(SHOTS, clips):
        edition = int(clip.parent.name)
        if clip != args.output / shot.name / str(edition) / "clip.mp4":
            raise ValueError("Wrong chapter order")
        expected.extend(validate(args, clip, shot, edition))
        stamp = clip.with_suffix(".json")
        if not stamp.exists():
            stamp = clip.with_name("verified.txt")
        provenance.append(dict(shot=shot.name, edition=edition, video=digest(clip), stamp=digest(stamp)))
    base = args.output / "deliveries"
    base.mkdir(exist_ok=True)
    target = base / str(next_edition(base))
    with tempfile.TemporaryDirectory(dir=base) as private:
        folder = Path(private) / "edit"
        folder.mkdir()
        listing = folder / "shots.txt"
        listing.write_text("".join(f"file '../../../{clip.relative_to(args.output).as_posix()}'\n" for clip in clips))
        chapters = folder / "chapters.txt"
        metadata = ";FFMETADATA1\ntitle=An Unlikely Morning\n"
        for i, shot in enumerate(SHOTS):
            metadata += f"[CHAPTER]\nTIMEBASE=1/24\nSTART={96*i}\nEND={96*(i+1)}\ntitle={shot.title}\n"
        chapters.write_text(metadata, encoding="utf8")
        movie = folder / "Morning.mp4"
        ffmpeg(args, "-safe", "0", "-f", "concat", "-i", listing, "-i", chapters, "-map", "0:v:0",
               "-map_metadata", "1", "-map_chapters", "1", "-an", "-c:v", "copy", "-movflags", "+faststart", movie)
        seal(args, movie, dict(width=args.width, encoder=encoder(args)), provenance, expected)
        listing.write_text(listing.read_text().replace("../../../", "../../"))
        folder.rename(target)
    # Each numbered delivery is immutable. The top-level MP4 is a convenience copy.
    for file in target.glob("Morning.*"):
        pending = args.output / (file.name + ".pending")
        shutil.copyfile(file, pending)
        pending.replace(args.output / file.name)
    print(target / "Morning.mp4", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cinema", type=Path, required=True)
    parser.add_argument("--deflicker", type=Path, required=True)
    parser.add_argument("--hdr", type=Path, help="HDR panorama for --scrim or retained HDR masters")
    room = parser.add_mutually_exclusive_group()
    room.add_argument("--morning-set", action="store_true",
                      help="use the 38C kitchen, props, materials and composition")
    room.add_argument("--cinematic-lighting", action="store_true",
                      help="finish hammer, pencils and Dawn with the 38B lighting and grades")
    room.add_argument("--tabletop", action="store_true",
                      help="use kitchen daylight for unpinned hammer and pencil chapters")
    room.add_argument("--scrim", action="store_true", help="previous bubble backdrop, requires --hdr")
    room.add_argument("--kitchen-window", action="store_true", help="look out at the 3D courtyard")
    room.add_argument("--kitchen-wide", action="store_true", help="wide inspection view of the 3D kitchen")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--keep", action="append", default=[], metavar="SHOT=VERSION",
                        help="explicitly retain a previously verified shot across renderer revisions")
    parser.add_argument("--refilter-splash", type=int, metavar="VERSION",
                        help="use a verified source render to rebuild the liquid filter and encode")
    parser.add_argument("--channels", choices=("beauty", "composite", "full"), default="beauty")
    parser.add_argument("--reserve-mib", type=int, default=1024)
    parser.add_argument("--look", action="append", default=[], metavar="SHOT=GRADE")
    parser.add_argument("--only", choices=[shot.name for shot in SHOTS], help="publish one chapter")
    soap = parser.add_mutually_exclusive_group()
    soap.add_argument("--burst", action="store_true", help="slow-motion puncture study for --only bubbles")
    soap.add_argument("--natural", action="store_true", help="rupture from drying and film instability")
    soap.add_argument("--macro", action="store_true", help="close-up of shedding in the drying study")
    soap.add_argument("--foam", action="store_true", help="adhesive wet foam network")
    soap.add_argument("--merge", action="store_true", help="contact film drainage and coalescence")
    soap.add_argument("--ligament", action="store_true", help="3D capillary breakup of a shed parcel")
    soap.add_argument("--contact", action="store_true", help="slow-motion noncoalescing bubble collision")
    parser.add_argument("--spp", type=int, help="override samples for --only, preserving shutter times")
    parser.add_argument("--film-temporal", action="store_true",
                        help="reconstruct kitchen soap reflections before grading using full EXRs")
    parser.add_argument("--fracture", action="store_true",
                        help="Use persistent fractured steel and hollow shells in hammer and dawn")
    parser.add_argument("--materials", type=Path, help="Phase 33A texture pack for production surfaces")
    parser.add_argument("--oak-studio", action="store_true",
                        help="side-lit oak setup at f/6.3 for photographic comparison")
    sheet = parser.add_mutually_exclusive_group()
    sheet.add_argument("--calibrated-spray", action="store_true",
                       help="apply the final Phase 32B crest calibration to the continuous sheet")
    sheet.add_argument("--continuous-sheet", action="store_true",
                       help="restore supported thin sheets and use wavelength-dependent breakup")
    sheet.add_argument("--rim-feed", action="store_true",
                       help="track liquid supply from the rim through stretching necks")
    sheet.add_argument("--cavity-closure", action="store_true",
                       help="fine sheet with viscous necks and a pressure-driven cavity return")
    sheet.add_argument("--fine-sheet", action="store_true",
                        help="80-cell impact sheet with multi-marker droplets and swept return")
    parser.add_argument("--swept-return", action="store_true",
                        help="include satellite breakup and swept liquid contacts in the splash")
    parser.add_argument("--satellites", action="store_true",
                        help="track interior satellite pinch-off in the adaptive splash")
    parser.add_argument("--geometry-temporal", action="store_true",
                        help="reconstruct full 48 fps splash EXRs before exposure pairing")
    parser.add_argument("--draft", action="store_true", help="two shutter times, four samples per source frame")
    args = parser.parse_args()
    if args.reserve_mib < 0 or (args.spp is not None and (not args.only or args.draft)):
        parser.error("Check disk reserve, or use --spp with --only and without --draft")
    requested = args.keep
    args.keep = {}
    for item in requested:
        key, _, version = item.partition("=")
        if (key not in {shot.name for shot in SHOTS} or not version.isdecimal()
                or int(version) == 0 or key in args.keep):
            parser.error(f"Invalid edition {item}")
        args.keep[key] = int(version)
    if args.refilter_splash is not None and (args.refilter_splash < 1 or "splash" in args.keep):
        parser.error("Use a positive source version and omit --keep splash when refiltering")
    if args.width % 32 or not 160 <= args.width <= 3840:
        parser.error("Expected width 160 to 3840 in multiples of 32")
    args.output.mkdir(exist_ok=True, parents=True)
    looks = args.look
    args.look = {}
    for item in looks:
        name, _, value = item.partition("=")
        if (name in args.keep or name in args.look or name not in {shot.name for shot in SHOTS}
                or value not in ("off", "daylight", "neutral", "pearl", "ember",
                                 "hammer-daylight", "pencil-daylight", "twilight")):
            parser.error(f"Invalid look or retained chapter {item}")
        args.look[name] = value
    shots = [shot for shot in SHOTS if not args.only or shot.name == args.only]
    for study in ("burst", "natural", "contact", "macro", "foam", "merge", "ligament"):
        if getattr(args, study):
            if args.only != "bubbles" or "bubbles" in args.keep:
                parser.error(f"--{study} requires --only bubbles without a retained edition")
            shots = [replace(shots[0], solver=f"soap-{study}")]
    if args.tabletop or args.cinematic_lighting or args.morning_set:
        select = cinematic_lighting if args.cinematic_lighting else tabletop_shots
        if args.morning_set:
            select = morning_set
        try:
            shots = select(shots, args.keep)
        except ValueError as error:
            parser.error(str(error))
    if args.scrim or args.kitchen_wide or args.kitchen_window:
        if args.only != "bubbles" or "bubbles" in args.keep:
            parser.error("Use --scrim, --kitchen-wide or --kitchen-window with an unpinned --only bubbles shot")
        if args.scrim:
            if args.hdr is None:
                parser.error("--scrim requires --hdr")
            shots = [replace(shots[0], rig="scrim", filter="interference")]
        else:
            rig = "kitchen-window" if args.kitchen_window else "kitchen-wide"
            shots = [replace(shots[0], rig=rig)]
    if (args.geometry_temporal or args.satellites or args.swept_return
            or args.fine_sheet or args.rim_feed or args.continuous_sheet
            or args.calibrated_spray or args.cavity_closure or args.oak_studio):
        if args.only != "splash" or "splash" in args.keep:
            parser.error("Use splash options only with an unpinned --only splash")
        if args.geometry_temporal:
            args.channels = "full"
    if args.film_temporal:
        if (args.only != "bubbles" or "bubbles" in args.keep or shots[0].rig != "kitchen"
                or shots[0].solver not in ("soap", "soap-contact", "soap-foam")):
            parser.error("--film-temporal needs an unpinned kitchen --only bubbles shot, optionally --contact or --foam")
        args.channels = "full"
    if args.draft:
        shots = [replace(shot, times=2, spp=4) for shot in shots]
    if args.spp is not None:
        if args.spp < 1 or args.spp % shots[0].times or args.only in args.keep:
            parser.error("Use a positive multiple of the shutter count for an unpinned shot")
        shots = [replace(shots[0], spp=args.spp)]
    with exclusive(args.output):
        clips = [chapter(args, shot) for shot in shots]
        if args.only:
            print(clips[0])
        else:
            assemble(args, clips)


if __name__ == "__main__":
    main()
