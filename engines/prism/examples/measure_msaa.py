"""Fixed geometry, linear display RGB errors against a 4x4 sample grid."""
import csv
from pathlib import Path

import numpy as np
from prism import Renderer

MODES = ("fxaa", "ssaa4", "msaa4", "deferred4", "selective4")
SIZE = (480, 360)


def linear(image):
    x = image[..., :3].astype(np.float32) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def mixed_fraction(frame):
    """Mirror same_surface in msaa.wgsl, including the depth tolerance."""
    depth = frame["ms_depth"]
    z = depth[::2, ::2]
    coherent = np.ones(z.shape, dtype=bool)
    for y, x in [(0, 1), (1, 0), (1, 1)]:
        other = depth[y::2, x::2]
        coherent &= (other < 1) == (z < 1)
        coherent &= np.abs(other - z) < 0.0005
        for key in ("ms_paint", "ms_normal", "ms_flags"):
            data = frame[key]
            coherent &= np.all(data[y::2, x::2] == data[::2, ::2], axis=2)
    return float(np.mean(~coherent))


def reference(renderer):
    w, h = SIZE
    renderer.configure(aa="off", ao=False, shadows=False, edges=0)
    frame = renderer.inspect((w * 4, h * 4))
    high = linear(frame["output"]).reshape(h, 4, w, 4, 3)
    goal = high.mean(axis=(1, 3))
    ids = frame["object"].reshape(h, 4, w, 4)
    edge = ids.min(axis=(1, 3)) != ids.max(axis=(1, 3))
    assert edge.any()
    return goal, edge


def measure(renderer, case, writer):
    renderer.load(case)
    if case == "saddle":
        renderer.configure(mode="studio")
    previous = {}
    scores = {aa: [] for aa in MODES}
    flicker = {aa: [] for aa in MODES}
    for step in range(5):
        if step:
            renderer.orbit(0.4, 0.15)
        goal, edge = reference(renderer)
        for aa in MODES:
            renderer.configure(aa=aa)
            image = renderer.render(SIZE)
            difference = linear(image) - goal
            scores[aa].append(float(np.abs(difference[edge]).mean()))
            if step:
                flicker[aa].append(float(np.abs(difference - previous[aa])[edge | last_edge].mean()))
            previous[aa] = difference
            if step == 0 and aa == "selective4":
                mixed = mixed_fraction(renderer.inspect(SIZE))
        last_edge = edge
    for aa in MODES:
        row = [case, aa, f"{np.mean(scores[aa]):.6f}", f"{np.mean(flicker[aa]):.6f}",
               f"{mixed:.6f}" if aa == "selective4" else ""]
        print(*row)
        writer.writerow(row)


if __name__ == "__main__":
    renderer = Renderer()
    print(renderer.adapter)
    with Path("target/msaa-quality.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["scene", "aa", "edge_mae", "change_in_error", "mixed_fraction"])
        for scene in ["coupling", "hub", "saddle"]:
            measure(renderer, scene, writer)
