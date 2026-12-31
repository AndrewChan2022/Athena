"""Measure distinct bright smoke bands along sensor columns at 768 x 432."""
import argparse
from pathlib import Path

import numpy as np

from tealight import decode
from tealight_folds import smooth
from tealight_transport import table


def profile(blue, drop):
    """Count separated bright bands after suppressing subpixel noise."""
    field = np.asarray(blue, dtype=np.float64)[None]
    for _ in range(8):
        field = smooth(field)
    signal = field[0]
    maxima = np.zeros_like(signal, dtype=bool)
    maxima[1:-1] = (signal[1:-1] > signal[:-2]) & (signal[1:-1] >= signal[2:])
    minima = []
    for sign in (-1, 1):
        low = signal.copy()
        blocked = np.zeros_like(maxima)
        for offset in range(1, 19):
            index = np.clip(np.arange(len(signal)) + sign * offset, 0, len(signal) - 1)
            other = signal[index]
            blocked |= other > signal
            low = np.where(blocked, low, np.minimum(low, other))
        minima.append(low)
    prominence = signal - np.maximum(*minima)
    return maxima & (signal > 16) & (prominence >= drop), signal, prominence


def bands(blue, drop=5.0):
    """Compatibility API for the point overlay."""
    return profile(blue, drop)[0]


def widths(peaks, signal, prominence):
    """Full vertical width at half local prominence in sensor pixels."""
    y, x = np.nonzero(peaks)
    level = signal[y, x] - 0.5 * prominence[y, x]
    width = np.zeros_like(level)
    for sign in (-1, 1):
        previous = signal[y, x]
        pending = np.ones(len(y), dtype=bool)
        for step in range(1, 19):
            value = signal[np.clip(y + sign * step, 0, len(signal) - 1), x]
            hit = pending & (value <= level)
            fraction = (previous[hit] - level[hit]) / (previous[hit] - value[hit])
            width[hit] += step - 1 + fraction
            pending[hit] = False
            previous = value
        if pending.any():
            raise ValueError("Half-prominence crossing missing")
    return width


def characterize(blue, drop):
    peaks, signal, prominence = profile(blue, drop)
    width = widths(peaks, signal, prominence)
    count = peaks.sum(axis=0)
    return dict(active=int(np.sum(count >= 1)), layered=int(np.sum(count >= 2)),
                triple=int(np.sum(count >= 3)), ridges=int(count.sum()),
                median_px=float(np.median(width)) if width.size else None,
                thin=int(np.sum(width < 8)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("movie", type=Path)
    parser.add_argument("camera", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    results = []
    for name, path in [("baseline", args.baseline), ("candidate", args.movie), ("camera", args.camera)]:
        frames = decode(path, args.ffmpeg, photographed=name == "camera")
        for frame in range(90, 96):
            index = round(frame * 30000 / (1001 * 24)) if name == "camera" else frame
            blue = frames[index, 110:244, 100:380, 2]
            for drop in (3., 5., 8.):
                results.append(dict(source=name, frame=frame, drop=drop, **characterize(blue, drop)))
    table(args.output, results)


if __name__ == "__main__":
    main()
