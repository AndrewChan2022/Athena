"""Create or reopen one checkpointed, ungraded linear master per cinematic shot."""
import hashlib
import json
import subprocess

from production.jobs import BASE, STOPS, Sequence, digest, environment, exclusive, prepare


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def material_inputs(root):
    if root is None or not root.is_dir():
        raise ValueError("Missing production material directory")
    result = {}
    for stem in ("ceramic", "wood", "wax", "metal", "egg"):
        maps = ["roughness", "height"]
        if stem in ("ceramic", "wood", "egg"):
            maps.append("color")
        for channel in maps:
            path = root / f"{stem}-{channel}.png"
            if not path.is_file():
                raise ValueError(f"Missing material map {path.name}")
            result[path.name] = digest(path)
    return result


def material_source(args, morning):
    directory = getattr(args, "materials", None)
    if morning and directory is None:
        return BASE / "assets/studio"
    return directory


def configuration(args, shot):
    settings = dict(PRISM_RIG=shot.rig, PRISM_GRADE="off")
    assets = {}
    if shot.morning_set:
        settings["PRISM_SET"] = "morning"
    advanced = getattr(args, "fracture", False) or shot.advanced_fracture
    if advanced and shot.name in ("hammer", "dawn"):
        settings["PRISM_FRACTURE"] = "advanced"
    materials = material_source(args, shot.morning_set)
    if materials is not None and shot.name != "bubbles":
        assets["PRISM_MATERIALS"] = material_inputs(materials)
    if shot.rig in ("scrim", "panorama") and shot.solver.startswith("soap"):
        settings.update(PRISM_HDR_EV="0.55", PRISM_HDR_YAW="155")
        assets["PRISM_HDR"] = digest(args.hdr)
    if shot.solver == "flip":
        if getattr(args, "calibrated_spray", False):
            settings["PRISM_CAPILLARY"] = "calibrated"
        elif getattr(args, "continuous_sheet", False):
            settings["PRISM_CAPILLARY"] = "continuous"
        elif getattr(args, "rim_feed", False):
            settings["PRISM_CAPILLARY"] = "rim"
        elif getattr(args, "cavity_closure", False):
            settings["PRISM_CAPILLARY"] = "closure"
        elif getattr(args, "fine_sheet", False):
            settings["PRISM_CAPILLARY"] = "sheet"
        elif getattr(args, "swept_return", False):
            settings["PRISM_CAPILLARY"] = "swept"
        else:
            settings["PRISM_CAPILLARY"] = "satellites" if getattr(args, "satellites", False) else "adaptive"
    f_number = 11.0 if shot.solver in ("soap-macro", "soap-ligament") else STOPS.get(shot.name, 2.0)
    if shot.solver == "flip" and getattr(args, "oak_studio", False):
        settings["PRISM_OAK_STUDIO"] = "side-lit"
        f_number = 6.3
    if shot.rig == "twilight":
        f_number = 4.0
    elif shot.rig == "tabletop":
        f_number = {"impact": 5.6, "hammer": 3.2, "pencils": 4.0}[shot.name]
    elif shot.rig == "kitchen":
        f_number = 32.0 if shot.solver in ("soap-macro", "soap-ligament") else 10.0
    elif shot.rig in ("kitchen-wide", "kitchen-window"):
        f_number = 16.0
    mode = shot.filter
    if shot.name == "candle" and "PRISM_MATERIALS" in assets and mode == "halton-patch":
        # A broader spatial pass suppresses isolated subsurface paths in dim wax.
        mode = "halton"
    return dict(version=2, shot=shot.name, binary=digest(args.cinema), width=args.width,
                fps=shot.rate, samples=shot.spp, times=shot.times, angle=shot.angle,
                mode=mode, channels=args.channels, space="srgb", solver=shot.solver,
                stops={shot.name: f_number}, environment=settings, assets=assets)


def master_root(args, job):
    return args.output / "masters" / job["shot"] / identity(job)


def open_sequence(args, job, *, resume):
    root = master_root(args, job)
    path = root / "production.json"
    previous = json.loads(path.read_text("utf8")) if path.exists() else None
    settings = job["environment"].copy()
    if "PRISM_MATERIALS" in job["assets"]:
        materials = material_source(args, settings.get("PRISM_SET") == "morning")
        if material_inputs(materials) != job["assets"]["PRISM_MATERIALS"]:
            raise ValueError("Material maps changed during production")
        settings["PRISM_MATERIALS"] = str(materials.resolve())
    if "PRISM_HDR" in job["assets"]:
        if args.hdr is None or digest(args.hdr) != job["assets"]["PRISM_HDR"]:
            raise ValueError("HDR changed during production")
        settings["PRISM_HDR"] = str(args.hdr.resolve())
    if resume:
        prepare(root, job, previous)
    elif previous != job:
        raise ValueError("Missing or incompatible source master")
    return Sequence(root, dict(job, environment=settings), args.reserve_mib, args.cinema.resolve())


def inventory(sequence):
    rows = []
    shot = sequence.job["shot"]
    for i in range(sequence.job["fps"] * 4):
        stem = f"{shot}-{i:03}"
        record = sequence.check(stem)
        if not record:
            raise ValueError(f"Missing or damaged source {stem}")
        rows.append(dict(stem=stem, files=record["files"], exposure=record["profile"]["exposure"]))
    return rows


def develop(args, job, folder, grade, expected=None, *, grade_ev=None):
    root = master_root(args, job)
    shot = job["shot"]
    with exclusive(root):
        sequence = open_sequence(args, job, resume=expected is None)
        if expected is None:
            sequence.resume(shot, 0, job["fps"] * 4)
        rows = inventory(sequence)
        if expected is not None and rows != expected:
            raise ValueError("Source master differs from the published edition")
        source = root / "frames"
        if getattr(args, "geometry_temporal", False):
            if shot != "splash" or job["channels"] != "full" or job["fps"] != 48 or job["solver"] != "flip":
                raise ValueError("Geometry reconstruction requires full 48 fps FLIP masters")
            sequence.budget(args.width ** 2 * 12 * len(rows))
            resolved = folder / "geometry-linear"
            subprocess.run([args.deflicker, source, resolved, shot, str(len(rows)), "--geometry"],
                           check=True, env=environment())
            source = resolved
        elif getattr(args, "film_temporal", False):
            if (shot != "bubbles" or job["channels"] != "full" or job["fps"] != 24
                    or job["solver"] not in ("soap", "soap-contact", "soap-foam")
                    or job["environment"].get("PRISM_RIG") != "kitchen"):
                raise ValueError("Film reconstruction requires full kitchen soap masters")
            sequence.budget(args.width ** 2 * 12 * len(rows))
            resolved = folder / "film-linear"
            subprocess.run([args.deflicker, source, resolved, shot, str(len(rows)), "--film"],
                           check=True, env=environment())
            source = resolved
        else:
            sequence.budget(args.width ** 2 * 4 * 96)
        exposures = folder / "exposures.txt"
        exposures.write_text("".join(f"{row['exposure']}\n" for row in rows), encoding="ascii")
        settings = dict(PRISM_GRADE=grade)
        if grade_ev is not None:
            settings["PRISM_GRADE_EV"] = str(grade_ev)
        subprocess.run([args.cinema, "develop", source, shot, folder / "frames",
                        str(job["fps"] // 24), exposures], check=True,
                       env=environment(settings))
        if inventory(sequence) != rows:
            raise ValueError("Source changed during development")
        return rows
