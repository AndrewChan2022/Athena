"""Full-range 8-bit 4:2:0 H.264 delivery for the native candle study."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from production import candle_rounding
from production.candle_delivery import COUNT, FPS, HEIGHT, WIDTH
from production.candle_finish import FIRST_SMOKE, LUMA, REGION, Smoke, ramp, smooth, track


def load_source(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != (HEIGHT, WIDTH, 3) or image.dtype != np.uint16:
        raise ValueError(f"Expected a 1920 x 1080 RGB16 image at {path}")
    return image


def rounding_kernel(bias_weight=1.94):
    # Negative off-center taps of the squared four-neighbor Laplacian.
    # Match local slopes while discouraging broad patches of rounding bias.
    laplace = np.zeros((7, 7), np.float32)
    laplace[3, 3] = 1.
    laplace[[2, 4], 3] = -0.25
    laplace[3, [2, 4]] = -0.25
    g = cv2.getGaussianKernel(7, 1.2, cv2.CV_32F)
    kernel = -cv2.filter2D(laplace, -1, laplace) - bias_weight * (g @ g.T)
    kernel[3, 3] = 0.
    return kernel * 0.70


def quantize_smoke(target, mask):
    """Choose nearby integers without blending radiance across frames."""
    result = np.rint(target)
    kernel = rounding_kernel()
    y, x = np.ogrid[:target.shape[0], :target.shape[1]]
    # Five groups separate every pair in the Laplacian stencil. Recompute
    # the residual between groups and leave the target image immutable.
    phase = (x + 2 * y) % 5
    for _ in range(2):
        for group in range(5):
            shift = cv2.filter2D(result - target, -1, kernel)
            bounded = mask * np.clip(shift, -0.34, 0.34)
            np.copyto(result, np.rint(target + bounded), where=phase == group)
    return result.clip(0, 255).astype(np.uint8)


class RoundingHistory:
    """Carry fractional rounding errors only inside a continuous cool plume."""

    def __init__(self):
        self.previous = None
        self.error = None
        self.band = None
        self.target = None
        self.result = None

    def resolve(self, target, mask, current):
        # A held exposure must not acquire sparkle as the feedback settles.
        if self.previous is not None and np.array_equal(self.target, target):
            if np.array_equal(self.previous.mask, mask):
                return self.result.copy()
        band = smooth(target, 1.) - smooth(target, 3.)
        adjusted = target
        if self.previous is not None:
            coords, valid = track(self.previous, current)
            shift = self.correction(band, coords, valid)
            adjusted = target + mask * shift
        result = quantize_smoke(adjusted, mask)
        # Reference the current unrounded signal. Never feed the old
        # image back as radiance or accumulate unbounded rounding debt.
        self.error = mask * np.clip(result - target, -1., 1.)
        self.previous = current
        self.band = band
        self.target = target.copy()
        self.result = result.copy()
        return result

    def correction(self, band, coords, valid):
        # Separate single-pixel sparkle from residuals that move with a fold.
        # The former biases the next rounding decision in display space.
        # Only the latter and a narrow band of detail follow the smoke.
        near = smooth(self.error, 0.84)
        fixed = self.error - near
        moving = smooth(self.error, 1.) - smooth(self.error, 3.)
        aligned = cv2.remap(moving, coords, None, cv2.INTER_LINEAR)
        prior = cv2.remap(self.band, coords, None, cv2.INTER_LINEAR)
        detail = np.clip(prior - band, -0.4, 0.4)
        confidence = valid * smooth(valid.astype(np.float32), 1.)
        change = 0.34 * fixed + 1.35 * aligned + 0.60 * detail
        return confidence * np.clip(change, -0.32, 0.32)


def smoke_target(luma, mask, support=None):
    # For a smooth quadratic fold, doubling sigma quadruples the
    # curvature bias. Cancel that leading term before integer conversion.
    near = smooth(luma, 3.2)
    far = smooth(luma, 6.4)
    curvature = near - far
    if support is None:
        support = mask
    gain = 1. - ramp(np.abs(curvature), 3., 7.)
    residual = near - luma + curvature / 3.
    correction = 0.88 * np.clip(residual, -0.96, 0.96)
    # Keep the previous broad contrast in dark smoke so the stronger
    # rounding support cannot deepen the dim side of a fold.
    shadow = np.clip(0.11 * (near - smooth(luma, 14.)), -0.52, 0.52)
    lit = np.clip(0.13 * (near - smooth(luma, 15.)), -0.61, 0.61)
    ridge = shadow + ramp(near, 14., 26.) * (lit - shadow)
    return luma + gain * (support * correction + mask * ridge)


def faint_support(luma, mask):
    """Lift partial coverage on the cool smoke fringe for playback only."""
    # The source mask already tests color, curvature and camera margins.
    # A pointwise remap cannot grow support into the background or wick.
    coverage = ramp(mask, 0.04, 0.32)
    faint = 1. - ramp(luma, 12., 19.)
    return mask + faint * np.maximum(coverage - mask, 0.)


def plume_exposure(bgr16, history):
    bgr = bgr16[REGION].astype(np.float32) / 257.
    current = Smoke(bgr)
    luma = bgr @ LUMA
    support = faint_support(luma, current.mask)
    target = smoke_target(luma, current.mask, support)
    current.mask = support
    values = history.resolve(target, current.mask, current)
    return candle_rounding.Exposure(target, current.mask, values), current


def refine_luma(plane, bgr16, history=None):
    """Confine rounding changes to the cool plume above the ember."""
    if history is None:
        history = RoundingHistory()
    exposure, _ = plume_exposure(bgr16, history)
    exposure.apply(plane[REGION])


def prepare_plume(source, expected, *, stabilize=False):
    frames = []
    history = RoundingHistory()
    previous = None
    for index, name in enumerate(expected):
        image = load_source(source / name)
        if index < FIRST_SMOKE:
            continue
        frame, current = plume_exposure(image, history)
        frames.append(frame)
        if previous is not None:
            candle_rounding.connect(frames, previous, current)
        previous = current
    candle_rounding.refine(frames, rounding_kernel(bias_weight=2.6))
    if stabilize:
        candle_rounding.stabilize_detail(frames)
    return frames


def encode(source, output, ffmpeg, *, stabilize=False):
    if output.suffix.lower() != ".mp4":
        raise ValueError("Expected an MP4 output path")
    expected = [f"candle-{i:03}.png" for i in range(COUNT)]
    if sorted(p.name for p in source.glob("candle-*.png")) != expected:
        raise ValueError("Expected 96 consecutive RGB16 images")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        candidate = Path(work) / "candidate.mp4"
        encode_frames(source, expected, candidate, ffmpeg, stabilize=stabilize)
        candidate.replace(output)


def encode_frames(source, expected, output, ffmpeg, *, stabilize=False):
    # Use the previous BT.709 transform and chroma sampling throughout.
    common = [ffmpeg, "-nostdin", "-v", "error"]
    convert = common + [
        "-framerate", str(FPS), "-i", str(source / "candle-%03d.png"),
        "-vf", "format=gbrp16le,zscale=matrixin=gbr:matrix=709:rangein=full:range=full:dither=none,format=yuv420p",
        "-an", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
    ]
    # Finer quantization matrices keep small luma differences through
    # block coding while staying within the standard AVC High profile.
    parameters = [
        "bframes=0", "psy=0", "trellis=0", "deadzone-intra=0", "deadzone-inter=0",
        "cqm4=" + ",".join(["8"] * 16), "cqm8=" + ",".join(["8"] * 64),
    ]
    color = ["-pix_fmt", "yuv420p", "-color_range", "pc", "-colorspace", "bt709"]
    compress = common + [
        "-y", "-f", "rawvideo", *color, "-s", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-profile:v", "high",
        "-qp", "1", "-x264-params", ":".join(parameters), *color,
        "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(output),
    ]
    plume = prepare_plume(source, expected, stabilize=stabilize)
    size = WIDTH * HEIGHT * 3 // 2
    with subprocess.Popen(convert, stdout=subprocess.PIPE) as reader:
        with subprocess.Popen(compress, stdin=subprocess.PIPE) as writer:
            for i, name in enumerate(expected):
                frame = bytearray(reader.stdout.read(size))
                if len(frame) != size:
                    raise ValueError(f"Incomplete 4:2:0 frame at {name}")
                if i >= FIRST_SMOKE:
                    plane = np.frombuffer(frame, np.uint8, WIDTH * HEIGHT).reshape(HEIGHT, WIDTH)
                    plume[i - FIRST_SMOKE].apply(plane[REGION])
                writer.stdin.write(frame)
            writer.stdin.close()
            if reader.stdout.read(1) or reader.wait() or writer.wait():
                raise RuntimeError("Unexpected conversion length or encoder failure")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--stabilize", action="store_true", help="38E motion-guided integer detail pass")
    args = parser.parse_args()
    cv2.setNumThreads(3)
    encode(args.source, args.output, args.ffmpeg, stabilize=args.stabilize)
