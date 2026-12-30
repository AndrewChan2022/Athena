"""Summarize the native Impulse sheet controls and spray lifetime tests."""
import argparse
import ast
import json
import math
from pathlib import Path
import re


def diameters(histogram, spacing):
    """Number and volume quantiles for equal-volume markers after mergers."""
    if not histogram or spacing <= 0 or not math.isfinite(spacing):
        raise ValueError("Missing distribution or invalid marker spacing")
    if any(volume < 1 or count < 1 for volume, count in histogram.items()):
        raise ValueError("Expected positive sizes and frequencies")
    sizes = sorted(histogram)
    number = sum(histogram.values())
    markers = sum(size * histogram[size] for size in sizes)

    def diameter(size):
        return spacing * (6 * size / math.pi) ** (1 / 3)

    def quantile(fraction, by_volume):
        remaining = fraction * (markers if by_volume else number)
        for size in sizes:
            remaining -= histogram[size] * (size if by_volume else 1)
            if remaining <= 0:
                return diameter(size)
        raise ValueError("Quantile out of range")

    area = sum(histogram[size] * diameter(size) ** 2 for size in sizes)
    cubic = sum(histogram[size] * diameter(size) ** 3 for size in sizes)
    return dict(count=number, detached_markers=markers, single_fraction=histogram.get(1, 0) / number,
                number_median_m=quantile(0.5, False), d32_m=cubic / area,
                dv10_m=quantile(0.1, True), dv50_m=quantile(0.5, True), dv90_m=quantile(0.9, True),
                sizes_in_markers=histogram)


def read_run(block, spacing):
    accounting = re.findall(r"withdrawn (\d+) returned (\d+) airborne (\d+)", block)
    if not accounting or any(int(w) != int(r) + int(a) for w, r, a in accounting):
        raise ValueError("Inconsistent marker ownership")
    withdrawn, returned, airborne = map(int, accounting[-1])
    if airborne or not withdrawn:
        raise ValueError("Expected a complete return to bulk")
    final = re.search(r"(Flip\(0\.94\)|Apic) 820 height .*?max CFL (\S+) div (\S+)", block)
    cuts = re.findall(r"separated (\d+), satellites (\d+)", block)
    if not final or not cuts:
        raise ValueError("Incomplete solver run")
    method, cfl, divergence = final.groups()
    separated, satellites = map(int, cuts[-1])
    stats = block.split("spray diagnostics ")[-1].splitlines()[0]
    counts = {name: int(value) for name, value in re.findall(r"(\w+): (\d+)", stats)}
    sizes = ast.literal_eval(re.search(r"landing_sizes: (\{[^}]*\})", stats)[1])
    ages = ast.literal_eval(re.search(r"landing_ages: (\[[^\]]*\])", stats)[1])
    distribution = diameters(sizes, spacing)
    # One central rebound is returned separately from the size histogram.
    if (sum(ages) != distribution["count"] or counts["landed"] != sum(ages) + 1
            or counts["emitted"] != counts["landed"] + counts["merged"]
            or separated != counts["emitted"] - 1 or satellites > separated):
        raise ValueError("Inconsistent release, merger or landing counts")
    central = round((4 / 3) * math.pi * (0.081 / spacing) ** 3)
    if distribution["detached_markers"] + central != returned:
        raise ValueError("Size histogram does not account for the withdrawn volume")
    return method, dict(spacing_m=spacing, cuts=separated, satellites=satellites, mergers=counts["merged"],
                        withdrawn=withdrawn, returned=returned, max_cfl=float(cfl), max_divergence=float(divergence),
                        age_histogram=ages, at_least_25_ticks=sum(ages[3:]), longest_ticks=counts["longest_ticks"],
                        mean_age_ms=counts["lifetime_ticks"] * 1000 / (600 * sum(ages)), diameters=distribution)


def breakup_runs(log, mode, spacing):
    name = f"tests::{mode}_splash_returns_reserved_markers ..."
    if name not in log:
        raise ValueError(f"Missing {mode} solver run")
    block = log.split(name)[1].split("test offline::")[0]
    runs = re.findall(r"withdrawn 0 returned 0 airborne 0\n(?:Flip\(0\.94\)|Apic) 12 height .*?spray diagnostics [^\n]+",
                      block, re.DOTALL)
    results = dict(read_run(run, spacing) for run in runs)
    if len(runs) != 2 or set(results) != {"Flip(0.94)", "Apic"}:
        raise ValueError("Run the requested tests with --test-threads=1 and --nocapture")
    return results


def study(log, closure=False, rim=False, continuous=False, calibrated=False):
    if "test result: ok." not in log:
        raise ValueError("The native test suite must finish successfully")
    if closure or rim or continuous or calibrated:
        # Distances are solver units. The calibrated gravity gives a nominal
        # length conversion, independent of the marker ownership check.
        mode = "rim" if rim else "closure"
        if calibrated:
            mode = "calibrated"
        elif continuous:
            mode = "continuous"
        runs = breakup_runs(log, mode, 0.014)
        for run in runs.values():
            run["spacing_model"] = run.pop("spacing_m")
            sizes = run["diameters"]
            for field in tuple(sizes):
                if field.endswith("_m"):
                    sizes[field[:-2] + "_model"] = sizes.pop(field)
        return dict(ticks_per_second=600, age_bins=[0, 3, 10, 25, 100], results={mode: runs})
    controls = {}
    for name, tick, radius, height, volume in re.findall(
            r"control (\S+) tick=(\d+) p95=(\S+) height=(\S+) volume=(\S+)", log):
        controls.setdefault(name, {})[int(tick)] = dict(radius95_m=float(radius), height_m=float(height),
                                                       raised_m3=float(volume))
    for mode in ("sheet", "swept"):
        for side in (64, 80):
            if set(controls[f"{mode}-{side}"]) != {80, 120, 174, 225, 300}:
                raise ValueError("Missing grid control")
    results = {}
    for mode, spacing in [("swept", 0.0175), ("sheet", 0.014)]:
        results[mode] = breakup_runs(log, mode, spacing)
    return dict(ticks_per_second=600, age_bins=[0, 3, 10, 25, 100], controls=controls, results=results)


def front_spans(log, calibrated=False):
    """Read the widest face-connected region at each front-crown cutoff."""
    if "test result: ok." not in log:
        raise ValueError("Front continuity probe did not finish")
    modes = ("Calibrated", "Unfitted") if calibrated else ("Rim", "Continuous", "Unfitted")
    pending = {(mode, tick, floor) for mode in modes
               for tick in (174, *range(204, 241, 3)) for floor in (0.06, 0.10)}
    spans = {}
    pattern = r"span (\w+) (\d+) ([\d.]+) \((\d+), (\d+), (\d+)\)"
    for mode, time, height, bins, count, total in re.findall(pattern, log):
        tick = int(time)
        floor = float(height)
        key = (mode, tick, floor)
        span, size, live = map(int, (bins, count, total))
        if key not in pending or not (span <= 12 and span <= size <= live):
            raise ValueError(f"Invalid or duplicate front measurement {key}")
        pending.remove(key)
        spans.setdefault(mode, {}).setdefault(tick, {})[floor] = dict(
            sectors=span, connected_voxels=size, all_voxels=live)
    if pending:
        raise ValueError("Missing front measurements")
    return spans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument("--calibrated", action="store_true", help="read the final spray test")
    preset.add_argument("--continuous", action="store_true", help="read the continuous sheet test")
    preset.add_argument("--rim", action="store_true", help="read the rim supply test")
    preset.add_argument("--closure", action="store_true", help="read the standalone cavity return test")
    parser.add_argument("--span-log", type=Path, help="include the front continuity probe")
    args = parser.parse_args()
    if args.span_log and not (args.continuous or args.calibrated):
        parser.error("--span-log requires --continuous or --calibrated")
    result = study(args.log.read_text(encoding="utf-8-sig"), args.closure, args.rim, args.continuous, args.calibrated)
    if args.span_log:
        result["front_spans"] = front_spans(args.span_log.read_text(encoding="utf-8-sig"), args.calibrated)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=4) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
