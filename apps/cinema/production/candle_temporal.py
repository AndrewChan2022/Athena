"""Offline three-frame smoke reconstruction for the coupled-flame close-up."""
import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np


def smooth(value, sigma):
    return cv2.GaussianBlur(value, (0, 0), sigma)


class Exposure:
    def __init__(self, path):
        self.path = path
        self.image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if self.image is None:
            raise ValueError(f"Cannot read {path}")
        rgb = self.image.astype(np.float32)
        blue, green, red = cv2.split(rgb)
        y = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        # Only the cool, low-contrast plume in this backlit study. Erode
        # the support away from the hot wick, flame and sharp silhouettes.
        cool = np.minimum(blue - green, green - red)
        weight = np.clip((cool - 1.) / 4., 0., 1.) * np.clip((y - 3.) / 10., 0., 1.)
        gradient = np.abs(y - smooth(y, 1.4))
        weight *= np.clip((15. - gradient) / 9., 0., 1.)
        # Estimate support from a neighborhood. A single noisy channel
        # must not randomly switch the filter off inside a moving plume.
        support = smooth(weight, 1.2)
        self.mask = np.where(cool > 0., np.minimum(1., 1.22 * support), 0.)
        self.tracking = np.clip(smooth(y, 1.5) * 2.5, 0., 255.).astype(np.uint8)
        self.base = smooth(rgb, 1.25)
        self.detail = rgb - self.base
        # A coherent ridge has a gradient across several pixels, while
        # isolated path samples have high contrast only at one pixel.
        guide = smooth(y, 1.6)
        gx = cv2.Sobel(guide, cv2.CV_32F, 1, 0, scale=0.125)
        gy = cv2.Sobel(guide, cv2.CV_32F, 0, 1, scale=0.125)
        # Broad gradients in a narrow plume can be steep. Subtract
        # the local slope so smooth ramps do not preserve sample noise.
        gradient = cv2.magnitude(gx, gy)
        excess = gradient - smooth(gradient, 3.5)
        self.edge = np.clip((excess - 2.5) / 3., 0., 1.)


def flow(a, b):
    return cv2.calcOpticalFlowFarneback(a.tracking, b.tracking, None, 0.5, 4, 17, 3, 5, 1.2, 0)


def estimate(center, other, forward, backward):
    height, width = center.mask.shape
    y, x = np.indices((height, width), dtype=np.float32)
    coords = np.stack([x, y], axis=2) + forward

    def warp(value):
        return cv2.remap(value, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    # Reject disocclusions and inconsistent brightness. Reproject only
    # the high frequencies so past light cannot linger after extinction.
    error = np.sum((forward + warp(backward)) ** 2, axis=2)
    change = np.mean((center.base - warp(other.base)) ** 2, axis=2)
    trust = warp(other.mask) * np.exp(-error / 6. - change / 100.)
    return trust[..., None], warp(other.detail)


def resolve(window, edges):
    previous, center, following = window
    left, a = estimate(center, previous, edges[0][1], edges[0][0])
    right, b = estimate(center, following, *edges[1])
    # Recover spatially coherent detail. Keep large gradients that lack
    # temporal support instead of copying from a mismatched neighbor.
    confidence = left + right
    fused = (center.detail + left * a + right * b) / (1. + confidence)
    # Give repeatable structures priority over isolated high-frequency
    # outliers. Preserve strong edges even if motion is ambiguous.
    agreement = np.maximum(0., np.sign(center.detail) * (left * a + right * b))
    repeatable = np.clip(agreement / (np.abs(center.detail) + 1.), 0., 1.)
    # A lone outlier can repeat across frames with correlated samples.
    # Require spatial support too before retaining a weak texture.
    neighborhood = smooth(repeatable, 0.9)
    supported = repeatable * np.clip((neighborhood - 0.28) / 0.52, 0., 1.)
    strength = np.maximum(center.edge[..., None], supported)
    keep = strength + (1. - strength) * (0.04 + 0.06 * confidence)
    correction = center.mask[..., None] * (keep * fused - center.detail)
    return np.rint(np.clip(center.image + correction, 0., 255.)).astype(np.uint8)


def save(directory, frame, image):
    if not cv2.imwrite(str(directory / frame.path.name), image):
        raise OSError(f"Could not save {frame.path.name}")


def reconstruct(source, destination):
    if source.resolve() == destination.resolve():
        raise ValueError("Keep original frames in a separate directory")
    files = sorted(source.glob("candle-*.png"))
    if [p.name for p in files] != [f"candle-{i:03}.png" for i in range(96)]:
        raise ValueError("Expected the complete four-second sequence")
    destination.mkdir(exist_ok=True, parents=True)
    window = deque(maxlen=3)
    edges = deque(maxlen=2)
    for path in files:
        frame = Exposure(path)
        if window:
            last = window[-1]
            if last.image.shape != frame.image.shape:
                raise ValueError(f"Size changed at {path}")
            edges.append((flow(last, frame), flow(frame, last)))
        else:
            save(destination, frame, frame.image)
        window.append(frame)
        if len(window) == 3:
            save(destination, window[1], resolve(window, edges))
    save(destination, frame, frame.image)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    options = parser.parse_args()
    reconstruct(options.source, options.destination)
