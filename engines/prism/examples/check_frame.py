"""Capture or compare an agent baseline. Emit JSON and return nonzero on divergence."""
import argparse
import json

from prism import Renderer
from prism.regression import compare, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--scene", default="coupling")
    parser.add_argument("--aa", default="fxaa", choices=("off", "fxaa", "ssaa4"))
    parser.add_argument("--exposure", type=float, default=1.0)
    parser.add_argument("--color-steps", type=int, default=0)
    parser.add_argument("--float-atol", type=float, default=0.0)
    args = parser.parse_args()
    renderer = Renderer(args.scene)
    renderer.configure(aa=args.aa, exposure=args.exposure)
    frame = renderer.inspect((480, 360))
    if args.record:
        record(frame, args.baseline)
        result = {"ok": True, "recorded": args.baseline}
    else:
        result = compare(frame, args.baseline, color_steps=args.color_steps, float_atol=args.float_atol)
    result.update(adapter=renderer.adapter, scene=args.scene, slot_bytes=frame.resident_bytes)
    print(json.dumps(result, allow_nan=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
