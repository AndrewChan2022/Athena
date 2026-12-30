"""Offline refinement of integer smoke luma using both adjacent exposures."""
import cv2
import numpy as np

from production.candle_finish import ramp, smooth, track


def texture(target):
    return smooth(target, 0.9) - smooth(target, 5.2)


class Exposure:
    """Only the plume and its rounding state survive the input pass."""

    def __init__(self, target, mask, values):
        self.target = target
        self.mask = mask
        self.values = values
        self.links = []
        self.held = False
        self.detail = texture(target)
        self.shadow = 1. - ramp(smooth(target, 2.), 22., 33.)

    def apply(self, plane):
        np.copyto(plane, self.values, where=self.mask > 0.)


class Neighbor:
    def __init__(self, index, before, current):
        self.index = index
        coords, valid = track(before, current)
        # Store only the rectangle containing valid flow. The fixed-point
        # maps have the same subpixel precision as INTER_LINEAR.
        x, y, w, h = cv2.boundingRect(valid.astype(np.uint8))
        self.region = np.s_[y:y + h, x:x + w]
        self.weight = (valid * smooth(valid.astype(np.float32), 1.) * current.mask)[self.region].copy()
        if w and h:
            self.maps = cv2.convertMaps(coords[self.region], None, cv2.CV_16SC2)

    def warp(self, values):
        return cv2.remap(values, *self.maps, cv2.INTER_LINEAR)


def connect(frames, previous, current):
    """Link the last two frames while full motion guides are available."""
    a, b = frames[-2:]
    if np.array_equal(a.target, b.target) and np.array_equal(a.mask, b.mask):
        a.held = True
        b.held = True
        return
    a.links.append(Neighbor(len(frames) - 1, current, previous))
    b.links.append(Neighbor(len(frames) - 2, previous, current))


def curvature(values):
    return -0.25 * cv2.Laplacian(values, cv2.CV_32F)


def band(values):
    return smooth(values, 1.) - smooth(values, 3.)


def stabilize_detail(frames):
    """Optimize nearby integer choices in screen space and along reliable flow."""
    if len(frames) < 2:
        return
    samples = [frame.values.astype(np.float32) for frame in frames]
    bands = [band(plane) for plane in samples]
    # A one-code step costs the squared norm of each filter's impulse response.
    impulse = np.zeros((35, 35), np.float32)
    impulse[17, 17] = 1.
    response = band(impulse)
    diagonal = float(np.sum(response ** 2))
    adjacent = float(np.sum(response[:, 1:] * response[:, :-1]))
    # Cycle through single codes, vertical pairs and horizontal pairs.
    for iteration in range(9):
        axis = iteration % 3 - 1
        for parity in range(2):
            for i in range(parity, len(frames), 2):
                frame = frames[i]
                if frame.held:
                    continue
                refine_codes(frame, samples, bands, i, axis, diagonal, adjacent)
    for frame, values in zip(frames, samples, strict=True):
        frame.values = values.clip(0., 255.).astype(np.uint8)


def refine_codes(frame, samples, bands, i, axis, diagonal, adjacent):
    now = samples[i]
    fixed = np.zeros_like(now)
    moving = np.zeros_like(now)
    mass = np.zeros_like(now)
    for link in frame.links:
        if not link.weight.size:
            continue
        roi = link.region
        other = samples[link.index]
        fixed[roi] += link.weight * curvature(curvature(now - other))[roi]
        moving[roi] += link.weight * (bands[i][roi] - link.warp(bands[link.index]))
        mass[roi] += link.weight
    # The normalized Laplacian has squared norm 1.25, with a -0.5
    # inner product for adjacent taps. Use the same construction for
    # the wider moving band. Each pair must have two reliable tracks.
    supported = mass >= 0.35
    error = now - frame.target
    temporal = band(moving)
    spatial_cost = 1.25
    moving_cost = diagonal
    if axis >= 0:
        supported &= np.roll(supported, -1, axis)
        temporal += np.roll(temporal, -1, axis)
        fixed += np.roll(fixed, -1, axis)
        mass += np.roll(mass, -1, axis)
        spatial_cost -= 0.5
        moving_cost += adjacent
    step = -np.sign(temporal)
    fixed_gain = -step * fixed - 0.5 * spatial_cost * mass
    moving_gain = np.abs(temporal) - 0.5 * moving_cost * mass
    allowed = supported & (np.abs(error + step) <= 1.05)
    if axis >= 0:
        allowed &= np.abs(np.roll(error, -1, axis) + step) <= 1.05
        allowed &= (mass >= 1.6)
        allowed[-1, :] = False
        allowed[:, -1] = False
    allowed &= (fixed_gain > 0.) & (moving_gain > 0.)
    # Rank only changes predicted to reduce both costs. The wider band
    # has a smaller response per code, so normalize its contribution.
    gain = np.where(allowed, fixed_gain + 14. * moving_gain, 0.)
    peak = cv2.dilate(gain, np.ones((5, 5), np.uint8))
    change = np.where(allowed & (gain == peak), step, 0.)
    if axis >= 0:
        # Suppress ties so a pixel never belongs to two simultaneous steps.
        change[np.roll(change, 1, axis) != 0.] = 0.
        change += np.roll(change, 1, axis)
    now += change
    bands[i] = band(now)


def refine(frames, kernel):
    if len(frames) < 2:
        return
    y, x = np.ogrid[:frames[0].mask.shape[0], :frames[0].mask.shape[1]]
    phase = (x + 2 * y) % 5
    groups = [phase == i for i in range(5)]
    # A pass over even frames reads only odd frames and vice versa.
    # Always bound corrections relative to the original float target.
    for _ in range(6):
        for parity in range(2):
            for frame in frames[parity::2]:
                if not frame.held:
                    refine_frame(frame, frames, kernel, groups)


def refine_frame(frame, frames, kernel, groups):
    fine = np.zeros_like(frame.target)
    bias = np.zeros_like(frame.target)
    trusted = np.zeros_like(frame.mask, dtype=bool)
    for link in frame.links:
        if not link.weight.size:
            continue
        roi = link.region
        other = frames[link.index]
        error = (other.values - other.target) * other.mask
        # Keep pixel-sized rounding noise coherent on screen. Larger
        # residuals follow the motion of the folds in both directions.
        fixed = -0.25 * cv2.Laplacian(error, cv2.CV_32F)
        moving = smooth(error, 1.) - smooth(error, 3.)
        delta = link.warp(other.detail) - frame.detail[roi]
        fine[roi] += link.weight * fixed[roi]
        bias[roi] += link.weight * (1.30 * link.warp(moving) + 0.98 * np.clip(delta, -0.8, 0.8))
        trusted[roi] |= link.weight > 0.
    if not trusted.any():
        return
    # A missing or occluded neighbor contributes no signal.
    target = frame.target + np.clip(bias / len(frame.links), -0.42, 0.42)
    fixed = fine * (0.56 / len(frame.links))
    values = frame.values.astype(np.float32)
    # Center weight of the normalized 7 x 7 Gaussian at sigma 1.2.
    center = cv2.getGaussianKernel(7, 1.2, cv2.CV_32F)[3, 0] ** 2
    for group in groups:
        error = values - target
        shift = cv2.filter2D(error, -1, kernel)
        # Ease the bias penalty in shadows. Isolated one-code changes
        # there are more visible than small local rounding imbalances.
        mean = cv2.GaussianBlur(error, (7, 7), 1.2)
        shift += 0.39 * frame.shadow * (mean - center * error)
        update = target + frame.mask * np.clip(shift + fixed, -0.43, 0.43)
        np.copyto(values, np.rint(update), where=group & trusted)
    frame.values = values.clip(0, 255).astype(np.uint8)
