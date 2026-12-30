"""Drive a headless Prism inspection from Python and read native GPU values.

Run with a Python environment containing NumPy after cargo build --release.
"""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXECUTABLE = "prism.exe" if sys.platform == "win32" else "prism"
FORMATS = {
    "Depth32Float": ("<f4", 1),
    "R32Uint": ("<u4", 1),
    "Rgba8Unorm": ("u1", 4),
    "R8Unorm": ("u1", 1),
    "Rgba16Float": ("<f2", 4),
    "R16Float": ("<f2", 1),
}


def read_frame(folder):
    """Return unpadded arrays in [y, x, channel] order and an object lookup."""
    buffers = {}
    with (folder / "buffers.tsv").open(encoding="utf-8", newline="") as manifest:
        for row in csv.DictReader(manifest, delimiter="\t"):
            name = row["name"]
            dtype, channels = FORMATS[row["format"]]
            shape = (int(row["height"]), int(row["width"]))
            if channels > 1:
                shape += (channels,)
            raw = np.fromfile(folder / f"{name}.bin", dtype=dtype)
            buffers[name] = raw.reshape(shape)
    with (folder / "objects.tsv").open(encoding="utf-8", newline="") as table:
        objects = {int(row["object"]): row for row in csv.DictReader(table, delimiter="\t")}
    return buffers, objects


def inspect_frame(executable, scene, size="960x720"):
    """One process per capture. All returned arrays own their data after cleanup."""
    with tempfile.TemporaryDirectory(prefix="prism-") as folder:
        subprocess.run(
            [str(executable), "--scene", scene, "--size", size, "--inspect", folder],
            check=True,
        )
        return read_frame(Path(folder))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=ROOT / "target" / "release" / EXECUTABLE)
    parser.add_argument("--scene", default="coupling")
    args = parser.parse_args()
    buffers, objects = inspect_frame(args.exe, args.scene)
    mask = buffers["object"] != 0
    if not mask.any():
        print("No visible opaque geometry")
        return
    labels, counts = np.unique(buffers["object"][mask], return_counts=True)
    largest = labels[counts.argmax()]
    visible = objects[int(largest)]
    print(f"{len(labels)} visible objects, {mask.mean():.1%} viewport coverage")
    print(f"Largest projected area belongs to {visible['name']} (node {visible['node']})")
    if "ao" in buffers:
        visibility = buffers["ao"][mask].astype(np.float32) / 255
        print(f"Mean ambient visibility on surfaces = {visibility.mean():.4f}")
    if "display" in buffers:
        before = buffers["display"][:, :, :3].astype(np.int16)
        after = buffers["output"][:, :, :3].astype(np.int16)
        change = np.abs(after - before).max(axis=2)
        print(f"FXAA changed {(change > 0).mean():.1%} of pixels")


if __name__ == "__main__":
    main()
