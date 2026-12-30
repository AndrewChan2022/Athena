"""Bidirectional finishing for the six-bubble 1080p kitchen shot in full-range 4:2:0."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from production.candle_finish import ramp, smooth
from production.cinematic import COUNT, probe


HEIGHT = 1080
WIDTH = 1920
# Enclose the whole network including its motion, feather into the fixed set.
BOUNDS = (96, 992, 192, 1728)


def planes(frame):
    split = HEIGHT * WIDTH
    y, u, v = np.split(frame, [split, split + split // 4])
    return y.reshape(HEIGHT, WIDTH), u.reshape(HEIGHT // 2, WIDTH // 2), v.reshape(HEIGHT // 2, WIDTH // 2)


def regions(frame):
    top, bottom, left, right = BOUNDS
    y, u, v = planes(frame)
    half = np.s_[top // 2:bottom // 2, left // 2:right // 2]
    return y[top:bottom, left:right], u[half], v[half]


def guides(y):
    half = cv2.resize(y, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    return smooth(half, 0.85)


def motion(a, b):
    return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 15, 3, 5, 1.2, 0)


def warp(values, coords):
    return cv2.remap(values, coords, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def grid(shape):
    y, x = np.indices(shape, dtype=np.float32)
    return np.stack([x, y], axis=2)


def aligned(current, neighbor, forward, backward, coords):
    # Test the flow on the guide grid, but sample the original planes only once.
    sample = coords + forward
    inverse = cv2.remap(backward, sample, None, cv2.INTER_LINEAR)
    error = np.sum((forward + inverse) ** 2, axis=2)
    confidence = 1. - ramp(error, 0.04, 1.44)
    shift = 2. * cv2.resize(forward, None, fx=2., fy=2.)
    native = grid(current[0].shape) + shift
    other = [warp(neighbor[0], native), warp(neighbor[1], sample), warp(neighbor[2], sample)]
    # Reject changes of visibility and reflected color. A pane can slide across
    # an independent reflection, even when the low-frequency flow agrees.
    change = smooth(np.abs(current[0] - other[0]), 1.15)
    chroma = np.maximum(np.abs(current[1] - other[1]), np.abs(current[2] - other[2]))
    confidence *= 1. - ramp(smooth(chroma, 0.8), 4., 18.)
    weight = cv2.resize(confidence, None, fx=2., fy=2.) * (1. - ramp(change, 8., 35.))
    return other, weight


def resolve(center, links, taper):
    if not links:
        return center
    mass = np.ones_like(center[0])
    delta = [np.zeros_like(component) for component in center]
    for other, weight in links:
        mass += weight
        delta[0] += weight * (other[0] - center[0])
        half = cv2.resize(weight, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        for index in (1, 2):
            delta[index] += half * (other[index] - center[index])
    # Attenuate isolated sampling spikes while preserving sustained slopes.
    # Only recover contrast at larger scales around resolved moving edges.
    change = delta[0] / mass
    base = center[0] + np.clip(change, -18., 18.)
    fine = smooth(base, 0.67) - base
    contrast = smooth(base, 1.15) - smooth(base, 2.35)
    strength = ramp(smooth(np.abs(change), 1.), 0.12, 2.)
    correction = base - center[0] + strength * (0.54 * fine + 0.51 * contrast)
    # Do not borrow the previous frame's reflected energy. Return the
    # low-frequency component to the current exposure before clipping.
    correction -= smooth(correction, 2.7)
    taper = taper * ramp(mass, 1., 1.20)
    light = np.clip(center[0] + taper * np.clip(correction, -22., 22.), 0., 255.)
    # Saturated window cores cannot take the positive half of a contrast
    # correction. Remove the remaining local bias from their surroundings.
    light -= taper * smooth(light - center[0], 3.2)
    result = [light]
    blend = cv2.resize(taper / mass, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    for value, shift in zip(center[1:], delta[1:], strict=True):
        correction = shift * blend
        result.append(value + np.clip(correction - smooth(correction, 1.6), -8., 8.))
    return result


def exposures(stream):
    size = WIDTH * HEIGHT * 3 // 2
    for index in range(COUNT):
        raw = stream.read(size)
        if len(raw) != size:
            raise ValueError(f"Truncated frame at {index}")
        original = np.frombuffer(raw, np.uint8)
        data = [values.astype(np.float32) for values in regions(original)]
        yield original, data, guides(data[0])
    if stream.read(1):
        raise ValueError("Expected one four-second chapter")


def finish(stream, output):
    frames = exposures(stream)
    current = next(frames)
    coords = grid(current[2].shape)
    h, w = current[1][0].shape
    y, x = np.ogrid[:h, :w]
    border = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y))
    taper = ramp(border.astype(np.float32), 0., 64.)
    prior = None
    while current is not None:
        following = next(frames, None)
        links = []
        if prior is not None:
            links.append(aligned(current[1], prior[1], reverse, forward, coords))
        if following is not None:
            forward = motion(current[2], following[2])
            reverse = motion(following[2], current[2])
            links.append(aligned(current[1], following[1], forward, reverse, coords))
        result = current[0].copy()
        for plane, values in zip(regions(result), resolve(current[1], links, taper), strict=True):
            plane[:] = np.rint(values).clip(0, 255).astype(np.uint8)
        output.write(result.tobytes())
        prior = current
        current = following


def encode(args):
    probe(args, args.source, COUNT)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    common = [args.ffmpeg, "-nostdin", "-v", "error", "-xerror"]
    read = [*common, "-i", args.source, "-map", "0:v:0", "-fps_mode", "passthrough",
            "-pix_fmt", "yuvj420p", "-f", "rawvideo", "-"]
    with TemporaryDirectory(dir=args.output.parent) as folder:
        clip = Path(folder) / "bubbles.mp4"
        write = [*common, "-f", "rawvideo", "-s", "1920x1080", "-framerate", "24",
                 "-pix_fmt", "yuv420p", "-color_range", "pc", "-colorspace", "bt709", "-i", "-",
                 "-an", "-c:v", "libx264", "-preset", "medium", "-profile:v", "high", "-bf", "0",
                 "-crf", "7", "-color_range", "pc", "-colorspace", "bt709", "-color_primaries", "bt709",
                 "-color_trc", "bt709", "-movflags", "+faststart", clip]
        with subprocess.Popen(read, stdout=subprocess.PIPE) as reader:
            with subprocess.Popen(write, stdin=subprocess.PIPE) as writer:
                try:
                    finish(reader.stdout, writer.stdin)
                finally:
                    reader.stdout.close()
                    writer.stdin.close()
                if reader.wait() or writer.wait():
                    raise RuntimeError("Bubble delivery failed")
        probe(args, clip, COUNT)
        clip.replace(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    cv2.setNumThreads(4)
    encode(parser.parse_args())
