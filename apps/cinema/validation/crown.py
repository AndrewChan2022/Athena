"""Measure changes on the moving crown in 1080p, 48 fps Cinema PNG sequences."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np


# Include a margin for block motion. Both versions use identical windows.
BLOCK = 16


@dataclass(frozen=True)
class Window:
    x: int
    y: int
    width: int
    height: int
    radius: int

    @property
    def margin(self):
        return self.radius + 2


CROWN = Window(720, 416, 480, 352, 8)
TIPS = Window(640, 272, 640, 288, 16)
AREAS = {
    "crown": slice(0, CROWN.height),
    "rim": slice(0, 112),
    "sheet": slice(112, 272),
    "base": slice(272, CROWN.height),
}


def load_frames(executable, folder, first, end, window=CROWN):
    margin = window.margin
    width = window.width + 2 * margin
    height = window.height + 2 * margin
    crop = f"format=gray,crop={width}:{height}:{window.x - margin}:{window.y - margin}:exact=1"
    result = subprocess.run([
        executable, "-nostdin", "-loglevel", "error", "-xerror",
        "-start_number", str(first), "-i", str(folder / "splash-%03d.png"),
        "-frames:v", str(end - first), "-vf", crop, "-f", "rawvideo", "pipe:1",
    ], stdout=subprocess.PIPE, check=True)
    return np.frombuffer(result.stdout, np.uint8).reshape(end - first, height, width)


def interior(image, window=CROWN):
    m = window.margin
    return image[m:-m, m:-m]


def aligned_indices(a, c, window):
    """Find symmetric shifts using only the two endpoints of a three-frame window."""
    rows, cols = window.height // BLOCK, window.width // BLOCK
    y, x = np.indices((rows, cols))
    m = window.margin
    center = ((y * BLOCK + m) * a.shape[1] + x * BLOCK + m).ravel()
    offsets = np.arange(BLOCK)
    index = offsets[:, None] * a.shape[1] + offsets[None, :]
    flow = np.zeros_like(center)
    before = a.ravel()
    after = c.ravel()
    # Clamp the matching cost at occlusions. Zero wins ties on static patches.
    for step, radius, sample in [(2, window.radius, 3), (1, 1, 2)]:
        best = np.full(len(flow), np.inf)
        previous = flow.copy()
        taps = index[::sample, ::sample].reshape(1, -1)
        for dy in range(-radius, radius + 1, step):
            for dx in range(-radius, radius + 1, step):
                shift = previous + dy * a.shape[1] + dx
                left = before[(center - shift)[:, None] + taps]
                right = after[(center + shift)[:, None] + taps]
                error = np.minimum(np.abs(left - right), 30).mean(axis=1)
                error += 0.001 * (dx * dx + dy * dy)
                better = error < best
                flow[better] = shift[better]
                best[better] = error[better]
    shift = np.repeat(np.repeat(flow.reshape(rows, cols), BLOCK, 0), BLOCK, 1)
    pixels = interior(np.arange(a.size).reshape(a.shape), window)
    return pixels - shift, pixels + shift


def align(a, c, window=CROWN):
    left, right = aligned_indices(a, c, window)
    return a.ravel()[left], c.ravel()[right]


def moving_edges(a, b, c):
    dy, dx = np.gradient(interior(b, TIPS))
    contrast = np.hypot(dx, dy)
    motion = np.abs(interior(a, TIPS) - interior(c, TIPS))
    return (contrast > 12) & (motion > 25)


def paired_tips(old, new):
    """Apply one mask and one set of flow vectors to both sequences.

    The input mean is symmetric under exchange of sequences. This avoids
    preferentially testing pixels that are unusually sharp in one render.
    """
    if old.shape != new.shape or len(old) < 3:
        raise ValueError("Expected matching sequences of at least three frames")
    pixels = 0
    total = np.zeros(2)
    large = np.zeros(2, dtype=np.int64)
    for k in range(1, len(old) - 1):
        frames = [sequence[k - 1:k + 2].astype(np.float32) for sequence in (old, new)]
        a, b, c = 0.5 * (frames[0] + frames[1])
        edge = moving_edges(a, b, c)
        pixels += np.count_nonzero(edge)
        left, right = aligned_indices(a, c, TIPS)
        for index, (before, center, after) in enumerate(frames):
            mean = 0.5 * (before.ravel()[left] + after.ravel()[right])
            residual = (interior(center, TIPS) - mean)[edge]
            total[index] += np.square(residual).sum(dtype=np.float64)
            large[index] += np.count_nonzero(np.abs(residual) > 20)
    if pixels == 0:
        raise ValueError("No moving edges in the paired sequences")
    return pixels, np.sqrt(total / pixels), large


def measure(images):
    stats = {name: np.zeros(6) for name in AREAS}
    for k in range(1, len(images) - 1):
        a, b, c = images[k - 1:k + 2].astype(np.float32)
        left, right = align(a, c)
        current = interior(b)
        residual = current - 0.5 * (left + right)
        fixed = current - 0.5 * (interior(a) + interior(c))
        gradient = np.diff(current, axis=1)
        for name, region in AREAS.items():
            error = residual[region]
            stats[name] += [
                np.square(error).sum(dtype=np.float64),
                np.square(fixed[region]).sum(dtype=np.float64),
                np.count_nonzero(np.abs(error) > 20),
                error.size,
                np.square(gradient[region]).sum(dtype=np.float64),
                gradient[region].size,
            ]
    for name, (motion, fixed, jumps, count, energy, edges) in stats.items():
        print(f"{name}: compensated RMS {np.sqrt(motion / count):.3f}, "
              f"fixed RMS {np.sqrt(fixed / count):.3f}, "
              f"residuals over 20 {int(jumps)}, horizontal gradient RMS {np.sqrt(energy / edges):.3f}")


def measure_tips(images):
    """Focus on fast, high-contrast edges in the upper splash and spray."""
    pixels = 0
    large = 0
    total = 0.
    full = 0.
    full_large = 0
    for k in range(1, len(images) - 1):
        a, b, c = images[k - 1:k + 2].astype(np.float32)
        left, right = align(a, c, TIPS)
        current = interior(b, TIPS)
        error = current - 0.5 * (left + right)
        # Use the two neighbours to locate motion and the centre for edges.
        # Include the entire box as a separate check on changing mask size.
        edge = moving_edges(a, b, c)
        total += np.square(error[edge]).sum(dtype=np.float64)
        large += np.count_nonzero(np.abs(error[edge]) > 20)
        pixels += np.count_nonzero(edge)
        full += np.square(error).sum(dtype=np.float64)
        full_large += np.count_nonzero(np.abs(error) > 20)
    count = TIPS.width * TIPS.height * (len(images) - 2)
    print(f"tips RMS {np.sqrt(full / count):.3f}, residuals over 20 {full_large}")
    if pixels:
        print(f"moving edge RMS {np.sqrt(total / pixels):.3f}, samples {pixels}, "
              f"residuals over 20 {large} ({100 * large / pixels:.2f}%)")
    else:
        print("No moving edges")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--first", type=int, default=56)
    parser.add_argument("--end", type=int, default=145, help="Exclusive end frame")
    parser.add_argument("--tips", action="store_true", help="Measure upper strands and moving edges")
    parser.add_argument("--paired-tips", action="store_true", help="Use shared motion and edge pixels")
    args = parser.parse_args()
    if args.first < 0 or args.end < args.first + 3:
        parser.error("At least three frames are required")
    if args.paired_tips:
        if args.tips or len(args.folders) != 2:
            parser.error("--paired-tips takes exactly two folders and replaces --tips")
        frames = [load_frames(args.ffmpeg, path, args.first, args.end, TIPS) for path in args.folders]
        pixels, rms, large = paired_tips(*frames)
        for path, error, count in zip(args.folders, rms, large):
            print(f"{path} paired RMS {error:.3f}, {count}/{pixels} over 20 ({count / pixels:.2%})")
        return
    for folder in args.folders:
        print(folder, flush=True)
        window = TIPS if args.tips else CROWN
        frames = load_frames(args.ffmpeg, folder, args.first, args.end, window)
        if args.tips:
            measure_tips(frames)
        else:
            measure(frames)


if __name__ == "__main__":
    main()
