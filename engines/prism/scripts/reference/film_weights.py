"""Rebuild the Prism D65 table on stdout or print dense transmission references.

Supply a directory containing the original CIE CSV files. The table includes
attribution, source DOIs, modifications and the CC BY-SA 4.0 license.
"""

import argparse
import csv
import hashlib
import math
from pathlib import Path

HEADER = """// Derived from CIE 1931 2° colour matching functions (doi:10.25039/CIE.DS.xvudnb9b)
// and CIE standard illuminant D65 (doi:10.25039/CIE.DS.hjfjmt59), CIE.
// This adapted table is licensed under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).
// Sample 380..780 nm every 5 nm, multiply XYZ by D65, transform to linear
// sRGB and normalize each channel to unit sum. Fourth lane is 1 / wavelength in nm.
// Repackaged as a standalone array for Athena. Sample values are unchanged.
["""

XYZ_TO_RGB = (
    (3.2404542, -1.5371385, -0.4985314),
    (-0.969266, 1.8760108, 0.041556),
    (0.0556434, -0.2040259, 1.0572252),
)


def load(path, checksum):
    if hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() != checksum:
        raise ValueError(f"Unexpected CIE source data in {path}")
    with path.open(encoding="utf8", newline="") as source:
        return {int(row[0]): list(map(float, row[1:])) for row in csv.reader(source)}


def weights(directory, wavelengths):
    xyz = load(directory / "CIE_xyz_1931_2deg.csv", "17cca777db64b17170f06f67ce9d3ab7")
    daylight = load(directory / "CIE_std_illum_D65.csv", "03d4eb9b837c60671627c946fb534deb")
    rows = []
    for nm in wavelengths:
        rgb = []
        for channel in XYZ_TO_RGB:
            value = sum(a * b for a, b in zip(channel, xyz[nm]))
            rgb.append(value * daylight[nm][0])
        rows.append(rgb)
    totals = list(map(sum, zip(*rows)))
    for nm, row in zip(wavelengths, rows):
        yield [x / y for x, y in zip(row, totals)] + [1 / nm]


def reference(rows, thickness):
    index = 1.333
    r = ((index - 1) / (index + 1)) ** 2
    rgb = [0.0] * 3
    for row in rows:
        phase = math.tau * index * thickness * row[3]
        transmission = 1 / (1 + 4 * r * math.sin(phase) ** 2 / (1 - r) ** 2)
        for channel in range(3):
            rgb[channel] += transmission * row[channel]
    return rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    if args.reference:
        rows = list(weights(args.directory, range(360, 831)))
        for thickness in (0, 100, 380, 530, 1100):
            print(thickness, reference(rows, thickness))
        return
    rows = list(weights(args.directory, range(380, 781, 5)))
    print(HEADER)
    for row in rows:
        print("    [" + ", ".join(f"{value:.7e}" for value in row) + "],")
    print("]")


if __name__ == "__main__":
    main()
