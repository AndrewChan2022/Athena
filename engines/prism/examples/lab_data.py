"""Regenerate the small numerical fixture for the offline pixel lesson."""
import csv
import json
from pathlib import Path

import numpy as np
from prism import Renderer

root = Path(__file__).resolve().parents[1] / "showcase"
with (root / "passes/coupling/objects.tsv").open(encoding="utf8") as source:
    names = {int(row["object"]): row["name"] for row in csv.DictReader(source, delimiter="\t")}

renderer = Renderer("coupling")
renderer.configure(aa="fxaa")
frame = renderer.inspect((960, 720))
probes = []
for x, y in [(480, 484), (480, 546), (360, 424), (480, 415), (586, 174), (50, 60)]:
    row = int(frame["object"][y, x])
    sample = {"x": x, "y": y, "part": names.get(row, "Background"), "node": frame.object_at(x, y)}
    for key in ("paint", "normal", "flags", "depth", "object", "ao", "base", "display", "output"):
        raw = frame[key][y, x]
        if raw.dtype.kind == "f":
            raw = np.round(raw.astype(np.float64), 6)
        sample[key] = raw.tolist()
    probes.append(sample)
(root / "lab-data.js").write_text(
    "const probes = " + json.dumps(probes, indent=4, allow_nan=False) + ";\n",
    encoding="utf8",
)
