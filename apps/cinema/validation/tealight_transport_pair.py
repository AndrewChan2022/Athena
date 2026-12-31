"""Compare the two end-of-tick captures without comparing differently sampled films."""
from pathlib import Path

import numpy as np

from tealight_transport import rows, table


def compare(root, reference, control, observer="no-dispersion"):
    records = []
    for index in range(68, 96):
        first = rows(reference / f"{index:03}", "wake", 4)
        second = rows(control / f"{index:03}", "wake", 4)
        velocity = first[:, :3]
        delta = second[:, :3] - velocity
        ratio = np.sqrt(np.sum(delta**2, dtype=float) / np.sum(velocity**2, dtype=float))
        with np.load(root / "fields" / f"{index:03}.npz") as record:
            on = record["tau"][:80]
        with np.load(root / observer / f"{index:03}.npz") as record:
            off = record["tau"][:80]
        row = dict(frame=index, relative_wake_difference=ratio)
        for mode, values in [("on", on), ("off", off)]:
            row[mode + "_peak"] = values.max()
            row[mode + "_above_001"] = (values > 0.01).sum()
            if values.sum() > 0:
                center = np.sum(values * (100.5 + np.arange(280))) / values.sum()
            else:
                center = None
            row[mode + "_x"] = center
        records.append(row)
    table(root / "paired.csv", records)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--observer", choices=["no-dispersion", "isotropic"], default="no-dispersion")
    args = parser.parse_args()
    compare(args.root, args.reference, args.control, args.observer)
