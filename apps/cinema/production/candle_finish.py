"""Offline smoke finishing for the native 1080p coupled-flame shot."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from production.candle_delivery import COUNT, HEIGHT, WIDTH
from production.candle_temporal import flow, smooth


# Fixed camera. Include a margin for tracking, stop above the wick and
# feather the correction before the boundaries. The plume exits at the top.
REGION = np.s_[:714, 640:1280]
LUMA = np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)


def ramp(value, low, high):
    t = np.clip((value - low) / (high - low), 0., 1.)
    return t * t * (3. - 2. * t)


class Smoke:
    def __init__(self, bgr):
        self.image = bgr.astype(np.float32)
        blue, green, red = cv2.split(self.image)
        luma = self.image @ LUMA
        cool = np.minimum(blue - green, green - red)
        mask = smooth(ramp(cool, 1., 5.) * ramp(luma, 4., 13.), 2.)
        h, w = luma.shape
        y, x = np.ogrid[:h, :w]
        margin = np.minimum(h - 1 - y, np.minimum(x, w - 1 - x))
        self.mask = mask * ramp(margin.astype(np.float32), 0., 18.) * (cool > 0.)
        guide = cv2.resize(smooth(luma, 2.), (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        self.tracking = np.clip(guide * 3., 0., 255.).astype(np.uint8)

        # Two radii remove fine sampling noise. For a quadratic profile
        # the deviation of a Gaussian mean grows with sigma squared.
        # Compensate the leading curvature term to retain ridge contrast.
        near = smooth(self.image, 2.8)
        far = smooth(self.image, 5.6)
        curvature = near - far
        self.pilot = near + 0.57 * curvature
        self.band = self.pilot - smooth(self.pilot, 4.)
        # Steep changes, edges and the hot flame must stay in this frame.
        # A lone outlier sitting on a sharp fold should not inherit the
        # protection of the edge. Limit just its unsupported excursion
        # outside the eight-neighbor envelope, allowing one quantization step.
        ring = np.ones((3, 3), dtype=np.uint8)
        ring[1, 1] = 0
        envelope = np.clip(luma, cv2.erode(luma, ring), cv2.dilate(luma, ring))
        excess = luma - envelope
        protected = ramp(np.abs(curvature @ LUMA), 2., 6.)
        self.outlier = self.mask * protected * excess * ramp(np.abs(excess), 1., 2.)
        self.mask *= 1. - protected


def motion(a, b):
    h, w = a.mask.shape
    return 2. * cv2.resize(flow(a, b), (w, h), interpolation=cv2.INTER_LINEAR)


def track(before, current):
    # Reject occlusions and inconsistent forward/backward flow.
    shift = motion(current, before)
    reverse = motion(before, current)
    y, x = np.indices(current.mask.shape, dtype=np.float32)
    coords = np.stack((x, y), axis=2) + shift
    error = shift + cv2.remap(reverse, coords, None, cv2.INTER_LINEAR)
    support = cv2.remap(before.mask, coords, None, cv2.INTER_LINEAR)
    valid = (support > 0.75) & (current.mask > 0.75) & (np.sum(error ** 2, axis=2) < 2.25)
    return coords, valid


def transport(center, neighbor, forward, backward):
    h, w = center.mask.shape
    y, x = np.indices((h, w), dtype=np.float32)
    coords = np.stack((x, y), axis=2) + forward

    def warp(value):
        return cv2.remap(value, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    error = forward + warp(backward)
    distance = np.sum(error * error, axis=2)
    change = np.mean((center.pilot - warp(neighbor.pilot)) ** 2, axis=2)
    trust = warp(neighbor.mask) * np.exp(-distance / 6. - change / 25.)
    # Mix only band-limited texture. Broad illumination, including real
    # extinction and the wake, always comes from the current exposure.
    return trust[..., None], warp(neighbor.band) - center.band


def resolve_smoke(center, neighbors):
    update = np.zeros_like(center.image)
    total = np.ones_like(center.mask[..., None])
    for neighbor, forward, backward in neighbors:
        trust, residual = transport(center, neighbor, forward, backward)
        update += trust * np.clip(residual, -2., 2.)
        total += trust
    correction = center.pilot - center.image + update / total
    stabilized = center.image + center.mask[..., None] * correction
    return np.clip(stabilized - center.outlier[..., None], 0., 255.)


def quantize(bgr):
    """Round to nearby 8-bit colors with a joint color and luma error cost."""
    nearest = np.rint(bgr)
    residual = bgr - nearest
    error = residual @ LUMA
    # Test one step toward the target brightness in each channel. The
    # change in squared RGB error plus squared luma error must be negative.
    step = np.sign(error)
    cost = 1. - 2. * residual * step[..., None]
    cost += LUMA * (LUMA - 2. * np.abs(error[..., None]))
    v, u = np.nonzero(cost.min(axis=2) < 0.)
    channel = cost[v, u].argmin(axis=1)
    nearest[v, u, channel] += step[v, u]
    return np.clip(nearest, 0, 255).astype(np.uint8)


# The calibrated shot finishes extinguishing at frame 37. Keep the
# preceding flame and its entire transition out of the history window.
FIRST_SMOKE = 38


def load_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape != (HEIGHT, WIDTH, 3):
        raise ValueError(f"Expected a 1920 x 1080 source at {path}")
    return image


def save(directory, path, image, smoke=None):
    full = image.astype(np.uint16) * 257
    display = image.copy()
    if smoke is not None:
        full[REGION] = np.rint(257. * smoke).astype(np.uint16)
        display[REGION] = quantize(smoke)
    for subdir, pixels in (("rgb16", full), ("rgb8", display)):
        output = directory / subdir / path.name
        if not cv2.imwrite(str(output), pixels):
            raise OSError(f"Failed to write {output}")


def reconstruct(source, destination):
    if source.resolve() in {(destination / folder).resolve() for folder in ("", "rgb8", "rgb16")}:
        raise ValueError("Keep source images separate")
    files = sorted(source.glob("candle-*.png"))
    if [p.name for p in files] != [f"candle-{i:03}.png" for i in range(COUNT)]:
        raise ValueError("Expected 96 consecutive frames")
    for folder in ("rgb8", "rgb16"):
        (destination / folder).mkdir(parents=True, exist_ok=True)
    for path in files[:FIRST_SMOKE]:
        save(destination, path, load_image(path))

    # Each adjacent pair is tracked once in each direction. No filtered
    # frame ever becomes an input to a later frame.
    current = load_image(files[FIRST_SMOKE])
    center = Smoke(current[REGION])
    history = []
    for i in range(FIRST_SMOKE, COUNT - 1):
        image = load_image(files[i + 1])
        following = Smoke(image[REGION])
        forward = motion(center, following)
        backward = motion(following, center)
        neighbors = history + [(following, forward, backward)]
        save(destination, files[i], current, resolve_smoke(center, neighbors))
        history = [(center, backward, forward)]
        current = image
        center = following
    save(destination, files[-1], current, resolve_smoke(center, history))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    reconstruct(args.source, args.destination)
