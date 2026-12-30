"""Generate the original, tileable Phase 33A studio material pack."""
import argparse
from math import cos, sin, pi
from pathlib import Path
import subprocess

import numpy as np
from scipy.ndimage import gaussian_filter


def board(path):
    """A beveled serving board with continuous planar grain across the upper bevel."""
    rows = ["# Serving board, Z up. Top at zero, dimensions in scene units."]
    sides = 16
    count = 4 * sides
    for r, z in [(0.185, -0.116), (0.21, -0.092), (0.21, -0.024), (0.185, 0.)]:
        for i in range(count):
            quadrant = i // sides
            angle = (quadrant + i % sides / (sides - 1)) * pi / 2
            x = (1.48 if quadrant in (0, 3) else -1.48) + r * cos(angle)
            y = (0.72 if quadrant < 2 else -0.72) + r * sin(angle)
            rows.append(f"v {x:.7f} {y:.7f} {z}")
            rows.append(f"vt {x / 3.8 + 0.5:.7f} {y / 2.1 + 0.5:.7f}")

    def face(ids):
        rows.append("f " + " ".join(f"{j}/{j}" for j in ids))

    face(range(count, 0, -1))
    for layer in range(3):
        for i in range(count):
            a = layer * count + i + 1
            b = layer * count + (i + 1) % count + 1
            face([a, b, b + count, a + count])
    face(range(count * 3 + 1, count * 4 + 1))
    path.write_text("\n".join(rows) + "\n", encoding="ascii")


def generate(folder, ffmpeg):
    folder.mkdir(parents=True, exist_ok=True)
    board(folder / "board.obj")
    size = 512
    rng = np.random.default_rng(332101)
    y, x = np.indices((size, size)) * (2 * np.pi / size)

    def noise(sigma):
        value = gaussian_filter(rng.standard_normal(x.shape), sigma, mode="wrap")
        return value / value.std()

    def save(name, values):
        channels = 3 if values.ndim == 3 else 1
        pixels = np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)
        fmt = "rgb24" if channels == 3 else "gray"
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", fmt,
                        "-s", f"{size}x{size}", "-i", "-", "-frames:v", "1", folder / (name + ".png")],
                       input=pixels.tobytes(), check=True)

    # The slow warp and pores are periodic in both axes.
    warp = 2.7 * np.sin(x + 2 * np.sin(y)) + 1.2 * np.sin(3 * x - y) + 1.8 * noise((29, 44))
    phase = 27 * y + warp
    fibres = noise((0.6, 7.4))
    growth = (0.5 + 0.5 * np.cos(phase)) ** 5
    tone = 0.90 - 0.17 * growth + 0.057 * fibres + 0.042 * noise((6, 33))
    save("wood-color", tone[..., None] * [1.03, 0.945, 0.84])
    save("wood-height", 0.61 - 0.22 * growth + 0.081 * fibres)
    save("wood-roughness", 0.46 + 0.045 * growth - 0.024 * fibres)
    flecks = np.clip((noise(0.92) - 2.02) * 0.56, 0, 0.85)
    save("ceramic-color", 0.965 + 0.018 * noise(9) - 0.45 * flecks)
    save("ceramic-roughness", 0.245 + 0.013 * noise(4) + 0.08 * flecks)
    save("ceramic-height", 0.5 + 0.064 * noise(2.8) - 0.11 * flecks)
    pores = noise(0.58)
    mottling = noise(13)
    spots = np.clip((noise(1.35) + 0.22 * mottling - 2.05) * 0.49, 0, 0.6)
    save("egg-color", 0.972 + 0.02 * mottling - spots + 0.021 * pores)
    save("egg-height", 0.54 + 0.103 * pores - 0.11 * spots)
    save("egg-roughness", 0.47 + 0.044 * pores)
    brushing = noise((0.46, 19.0))
    save("metal-roughness", 0.265 + 0.047 * brushing + 0.014 * noise(3))
    save("metal-height", 0.5 + 0.082 * brushing)
    save("wax-roughness", 0.32 + 0.024 * noise(12))
    save("wax-height", 0.5 + 0.075 * noise(9) + 0.045 * noise(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    generate(args.folder, args.ffmpeg)
