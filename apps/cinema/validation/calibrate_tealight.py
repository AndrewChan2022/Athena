"""Select a return-puff calibration against synchronized 24 fps smoke windows."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np


def measure(clip):
    blue = clip[:, 110:244, 100:380, 2].astype(float)
    mask = blue > 16
    upper = mask[:, :80]
    area = upper.sum(axis=(1, 2))
    center = (upper.sum(axis=1) @ (np.arange(280) + 100.5)) / np.maximum(1, area)
    return mask, upper, center, area


def score(candidate, reference):
    mask, upper, center, area = measure(candidate)
    target, fold, x, pixels = measure(reference)
    # A missing fold incurs a position penalty rather than a fictitious center.
    offsets = np.where(area >= 32, np.abs(center - x), 140.)
    active = pixels >= 128
    if not active.any() or not fold[-1].any():
        raise ValueError("No upper fold in reference")
    position = np.average(offsets[active], weights=pixels[active])
    silhouette = np.logical_xor(mask, target).sum() / target.sum()
    trajectory = np.abs(mask.sum(axis=(1, 2)) - target.sum(axis=(1, 2))).sum() / target.sum()
    expansion = np.abs(area - pixels).sum() / pixels.sum()
    shared = (upper[-1] & fold[-1]).sum()
    union = (upper[-1] | fold[-1]).sum()
    iou = shared / union
    # Normalize one center error by the approximate radius of the photographed curl.
    loss = position / 45 + 0.55 * expansion + 0.45 * trajectory + 0.3 * silhouette + (1 - iou)
    return dict(loss=round(float(loss), 4), upper_x=round(float(center[-1]), 2),
                position=round(float(position), 2), upper_pixels=int(area[-1]),
                pixels=int(mask[-1].sum()), shared=int(shared), iou=round(float(iou), 4),
                last_three=area[-3:].tolist(), rgb_mae=round(float(np.abs(
                    candidate.astype(float)[:, 110:244, 100:380] -
                    reference.astype(float)[:, 110:244, 100:380]).mean()), 4))


def sequence(folder, ffmpeg):
    template = "tealight-%03d.png" if (folder / "tealight-095.png").exists() else "%03d.png"
    command = [ffmpeg, "-v", "error", "-start_number", "76", "-i", str(folder / template),
               "-vf", "scale=768:432", "-frames:v", "20", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    raw = subprocess.check_output(command)
    return np.frombuffer(raw, dtype=np.uint8).reshape(20, 432, 768, 3)


def pilot_command(cinema, folder, settings):
    clean = {key: value for key, value in os.environ.items()
             if not key.upper().startswith("ATHENA_TEA_")}
    clean["PRISM_SHUTTER_TIMES"] = "2"
    clean["ATHENA_TEA_CALIBRATION"] = "40k"
    clean["ATHENA_TEA_TRACERS"] = "1"
    for key, value in settings.items():
        clean["ATHENA_TEA_" + key] = value
    command = [str(cinema), "study", "tealight", "76..96", "512", "128",
               str(folder), "halton", "120", "3.2", "auto"]
    return command, clean


def sweep(cinema, root):
    cases = json.loads(Path(__file__).with_name("tealight_puffs.json").read_text(encoding="utf8"))
    for label, settings in cases.items():
        folder = root / f"jet{label}40k"
        folder.mkdir(parents=True, exist_ok=True)
        command, environment = pilot_command(cinema, folder, settings)
        with (folder / "render.log").open("w", encoding="utf8") as log:
            subprocess.run(command, env=environment, check=True, stdout=log, stderr=subprocess.STDOUT)
        yield folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Synchronized camera PNG directory")
    parser.add_argument("candidates", type=Path, nargs="*")
    parser.add_argument("--sweep", type=Path, help="Render all configured previews into this directory")
    parser.add_argument("--cinema", type=Path, help="Path to the release cinema executable")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if args.sweep is not None and args.cinema is None:
        parser.error("--sweep requires --cinema")
    if args.sweep is None and not args.candidates:
        parser.error("Pass one or more preview directories or --sweep")
    reference = sequence(args.reference, args.ffmpeg)
    if args.sweep is not None:
        args.candidates.extend(sweep(args.cinema, args.sweep))
    rows = {}
    for path in args.candidates:
        rows[path.name] = score(sequence(path, args.ffmpeg), reference)
    ranked = sorted(rows, key=lambda key: rows[key]["loss"])
    print(json.dumps({key: rows[key] for key in ranked}, indent=4))


if __name__ == "__main__":
    main()
