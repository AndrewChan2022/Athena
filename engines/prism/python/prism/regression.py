"""Compare producer outputs, preserving exact identity checks even with color tolerance."""
import json
from pathlib import Path
import numpy as np


def metadata(frame):
    return {
        "objects": list(frame.objects),
        "graph": frame.graph,
        "buffers": [[key, b.producer, b.format] for key, b in frame.buffers.items()],
    }


def record(frame, path):
    """Create a baseline once. Require a new path for an intentional rebaseline."""
    with Path(path).open("xb") as output:
        arrays = {key: b.pixels for key, b in frame.buffers.items()}
        np.savez_compressed(output, metadata=json.dumps(metadata(frame)), **arrays)


def compare(frame, path, *, color_steps=0, float_atol=0.0):
    """Return the first changed producer and per-attachment diagnostics in storage units."""
    if color_steps < 0 or float_atol < 0 or not np.isfinite([color_steps, float_atol]).all():
        raise ValueError("tolerances must be finite and non-negative")
    changes = []
    with np.load(path, allow_pickle=False) as expected:
        before = json.loads(str(expected["metadata"]))
        current = metadata(frame)
        for key in ("graph", "objects", "buffers"):
            if before[key] != current[key]:
                changes.append({"pass": "layout", "name": key})
        for key, b in frame.buffers.items():
            if key not in expected:
                continue
            left = expected[key]
            right = b.pixels
            entry = {"pass": b.producer, "name": key}
            if left.shape != right.shape or left.dtype != right.dtype:
                changes.append(dict(entry, expected=list(left.shape), actual=list(right.shape)))
                continue
            if right.dtype.kind == "f":
                limit = float_atol
            elif right.dtype == np.uint8 and key != "flags":
                limit = color_steps
            else:
                limit = 0
            delta = np.abs(right.astype(np.float64) - left.astype(np.float64))
            invalid = ~np.isfinite(delta)
            changed = (delta > limit) | invalid
            if np.any(changed):
                finite = delta[~invalid]
                changes.append(dict(
                    entry, samples=int(changed.sum()), invalid=int(invalid.sum()),
                    peak=float(finite.max()) if finite.size else None,
                    mean=float(finite.mean()) if finite.size else None,
                    index=list(map(int, np.unravel_index(np.argmax(delta), delta.shape))),
                ))
    return {
        "ok": not changes,
        "first_pass": changes[0]["pass"] if changes else None,
        "changes": changes,
    }
