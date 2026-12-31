"""Build a self-contained educational viewer from measured arrays and binary masks."""
import base64
import csv
import json
from pathlib import Path
import argparse

import numpy as np
from tealight import decode




def records(root, path):
    with (root / path).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def packed(field):
    return base64.b64encode(field.astype(np.uint8).tobytes()).decode("ascii")


def heat(field, cap):
    return packed(255 * np.sqrt(np.clip(field / cap, 0, 1)))


def layers(frame, root, movie, camera, observer="no-dispersion"):
    with np.load(root / "fields" / f"{frame:03}.npz") as data:
        raw = heat(data["raw"], 6e-8)
        liquid = heat(data["condensed"], 6e-8)
        tau = heat(data["tau"], 0.4)
    with np.load(root / observer / f"{frame:03}.npz") as data:
        control = heat(data["tau"], 0.4)
    ref = camera[round(frame * 30000 / 1001 / 24), 110:244, 100:380, 2] > 16
    sim = movie[frame, 110:244, 100:380, 2] > 16
    binary = packed(ref.astype(int) + 2 * sim)
    return [raw, liquid, control, tau, binary]


def paths(root):
    traces = {}
    for row in records(root, "fields/cores.csv"):
        point = [int(row["frame"]), float(row["px"]) - 100, float(row["py"]) - 110, float(row["swirl"])]
        traces.setdefault(row["track"], []).append(point)
    return list(traces.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("camera", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--phase", choices=["40J", "40K", "40L", "40M", "40N", "40O"], default="40J")
    parser.add_argument("--baseline-fields", type=Path)
    args = parser.parse_args()
    root = args.root
    movie = decode(root / "playback.mp4", args.ffmpeg)
    camera = decode(args.camera, args.ffmpeg, photographed=True)
    observer = "isotropic" if args.phase == "40L" else "no-dispersion"
    if args.phase in ("40M", "40N", "40O"):
        if args.baseline_fields is None:
            parser.error("Supply --baseline-fields for the previous shot")
        observer = args.baseline_fields.resolve()
    data = dict(planes=[layers(frame, root, movie, camera, observer) for frame in range(68, 96)],
                tracks=paths(root),
                masks=[row for row in records(root, "masks.csv") if row["region"] == "upper"],
                history=records(root, "fields/history.csv"))
    if args.phase in ("40N", "40O"):
        from tealight_bands import bands
        data["folds"] = []
        for frame in range(68, 96):
            index = round(frame * 30000 / (1001 * 24))
            pair = []
            for image in (movie[frame], camera[index]):
                signal = image[110:244, 100:380, 2]
                peaks = bands(signal)
                count = peaks.sum(axis=0)
                pair.append(dict(signal=packed(signal), points=np.flatnonzero(peaks).tolist(),
                                 two=int(np.sum(count >= 2)), three=int(np.sum(count >= 3))))
            data["folds"].append(pair)
    html = Path(__file__).with_name("tealight_transport.html").read_text(encoding="utf-8")
    control = "Control run. The same inlet and parent wind drive both simulations."
    if args.phase in ("40K", "40L"):
        control = "Frozen replay. The reference particles control refinement in both simulations."
    if args.phase == "40L":
        html = html.replace("dispersion off", "isotropic").replace("dispersion on", "anisotropic")
    if args.phase == "40M":
        html = html.replace("dispersion off", "40L").replace("dispersion on", "40M")
        control = "Previous shot. Both the gas forcing and dispersion settings changed."
    if args.phase == "40N":
        html = html.replace("dispersion off", "40M").replace("dispersion on", "40N")
        control = "Previous shot. The gas entrainment changed while wick release and optics stayed fixed."
    if args.phase == "40O":
        html = html.replace("dispersion off", "40N").replace("dispersion on", "40O")
        control = "Previous shot. Compare the delayed release, liquid fraction and bent sheet at the same time."
    html = html.replace("PHASE_LABEL", args.phase).replace("CONTROL_LABEL", control)
    (root / "explore.html").write_text(html.replace("DATA_JSON", json.dumps(data)), encoding="utf-8")


if __name__ == "__main__":
    main()
