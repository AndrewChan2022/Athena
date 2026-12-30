"""Compare RGB silhouette error against an offline 4×4 sample reference."""
import sys
import numpy as np
from prism import Renderer


def linear(rgb):
    x = rgb[..., :3].astype(np.float32) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def measure(r, scene):
    r.load(scene)
    r.configure(aa="off", ao=False, shadows=False, edges=0)
    w, h = 480, 360
    frame = r.inspect((w * 4, h * 4))
    samples = linear(frame["output"]).reshape(h, 4, w, 4, 3)
    target = samples.mean(axis=(1, 3))
    coverage = (frame["object"] != 0).reshape(h, 4, w, 4).sum(axis=(1, 3))
    rim = (coverage > 0) & (coverage < 16)
    print(scene, int(rim.sum()), "partially covered pixels")
    for aa in ("off", "fxaa", "ssaa4"):
        r.configure(aa=aa)
        frame = r.inspect((w, h))
        error = np.abs(linear(frame["output"])[rim] - target[rim]).mean()
        times = [sum(r.profile((w, h)).values()) for _ in range(11)]
        print(aa, f"MAE {error:.5f}, inspection slots {frame.resident_bytes / 2**20:.2f} MiB,",
              f"median passes {np.median(times):.4f} ms")


if __name__ == "__main__":
    renderer = Renderer()
    print(renderer.adapter)
    for name in sys.argv[1:] or ["coupling"]:
        measure(renderer, name)
