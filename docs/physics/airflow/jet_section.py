"""Generate the airflow lesson's signed curl sections from the GPU test log."""

from pathlib import Path
import sys


def read_sections(path):
    rows = {}
    raw = path.read_bytes()
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    for line in raw.decode(encoding).splitlines():
        if line.startswith("LIP "):
            _, tick, z, *values = line.split()
            rows[int(tick), int(z)] = [float(x) for x in values]
    for tick in (48, 72, 96):
        for z in range(4, 48):
            if len(rows.get((tick, z), [])) != 52:
                raise ValueError(f"Missing section at tick {tick}, row {z}. Enable IMPULSE_JET_SLICE.")
    return rows


def tint(n):
    low = [239, 244, 244]
    high = [11, 97, 156] if n < 0 else [198, 64, 29]
    rgb = [round(a + abs(n) * (b - a) / 10) for a, b in zip(low, high)]
    return "#" + "".join(f"{c:02x}" for c in rgb)


def plot(rows):
    yield '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 996 414" role="img" aria-labelledby="title description">'
    yield '<title id="title">Vortex shedding from the simulated inlet</title>'
    yield '<desc id="description">Three GPU slices show a pair of opposite signed vorticity peaks moving right after the inlet stops at 200 milliseconds. They are the two sides of a vortex ring.</desc>'
    yield '<rect width="996" height="414" rx="16" fill="#f9fbfc"/>'
    yield '<g font-family="Segoe UI, Arial, sans-serif" fill="#153446">'
    yield '<text x="37" y="38" font-weight="bold" font-size="22">Vorticity across the jet axis</text>'
    yield '<text x="955" y="38" text-anchor="end" font-size="15">GPU experiment   /   flow from left to right</text>'
    for i, tick in enumerate((48, 72, 96)):
        yield f'<g transform="translate({39+i*316} 88)">'
        yield f'<text y="-15" font-size="16" font-weight="bold">{round(1000*tick/240)} ms</text>'
        yield f'<text x="286" y="-15" text-anchor="end" font-size="14">{["Pulse ends","100 ms later","200 ms later"][i]}</text>'
        paths = {}
        for z in range(4, 48):
            values = rows[tick,z]
            for x, value in enumerate(values):
                n = round(max(-10, min(10, value / 4)))
                if n:
                    paths.setdefault(n,[]).append(f"M{5.5*x:g} {(47-z)*5.5:g}h5.5v5.5h-5.5Z")
        yield '<rect width="286" height="242" fill="#eff4f4"/>'
        for n, commands in paths.items():
            yield f'<path fill="{tint(n)}" shape-rendering="crispEdges" d="{"".join(commands)}"/>'
        yield '<path d="M38.5 0V242M0 121H286" fill="none" stroke="#647c88" stroke-dasharray="4 5"/>'
        yield '<rect width="286" height="242" fill="none" stroke="#93a6b1"/>'
        yield '</g>'
    yield '<text x="39" y="358" font-size="14">Dashed vertical line marks the end of the forcing slab. Horizontal line marks the jet axis.</text>'
    yield '<text x="39" y="393" font-size="15" font-weight="bold">Signed curl component ωy</text>'
    for n in range(-10, 11):
        yield f'<rect x="{310+(n+10)*14}" y="380" width="14" height="13" fill="{tint(n)}"/>'
    yield '<text x="302" y="392" text-anchor="end" font-size="14">−40</text>'
    yield '<text x="612" y="392" font-size="14">+40 s⁻¹</text>'
    yield '<text x="955" y="392" text-anchor="end" font-size="14">Same scale across all samples</text>'
    yield '</g></svg>'


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: jet_section.py GPU_TEST_LOG OUTPUT.svg")
    sections = read_sections(Path(sys.argv[1]))
    svg = "\n".join(plot(sections)) + "\n"
    Path(sys.argv[2]).write_bytes(svg.encode("utf-8"))
