"""Render a built-in study, inspect its graph and save the display pixels."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from prism import Renderer, scenes


def capture(scene, size):
    renderer = Renderer(scene)
    rgba = renderer.render(size)
    frame = renderer.inspect(size)
    return rgba, frame


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", choices=scenes(), default="coupling")
    parser.add_argument("--out", type=Path, default=Path("target/frame.npy"))
    args = parser.parse_args()
    rgba, frame = capture(args.scene, (640, 400))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as output:
        np.save(output, rgba)
    print(f"{args.scene} · {rgba.shape} · {rgba.dtype} · {args.out}")
    print(frame.graph)
    for name, attachment in frame.buffers.items():
        print(name, attachment.format, attachment.pixels.shape)


if __name__ == "__main__":
    main()
