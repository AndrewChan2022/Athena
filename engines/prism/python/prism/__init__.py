"""Read-only GPU snapshots and a reusable native Prism session."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from ._native import Session, scenes

__all__ = ["Attachment", "Frame", "Renderer", "scenes"]

_LAYOUT = {
    "Rgba8Unorm": ("u1", 4),
    "Rgba16Float": ("<f2", 4),
    "R16Float": ("<f2", 1),
    "Depth32Float": ("<f4", 1),
    "R32Uint": ("<u4", 1),
    "R8Unorm": ("u1", 1),
}


@dataclass(frozen=True)
class Attachment:
    producer: str
    format: str
    slot: int
    first: int
    last: int
    pixels: np.ndarray


class Frame:
    """Attachments in producer order. Arrays own references to immutable native byte copies."""

    def __init__(self, raw):
        self.graph = raw["graph"]
        self.objects = tuple(raw["objects"])
        self.buffers = {}
        for name, row in raw["buffers"].items():
            producer, fmt, (width, height), slot, first, last, data = row
            dtype, channels = _LAYOUT[fmt]
            shape = (height, width, channels) if channels > 1 else (height, width)
            pixels = np.frombuffer(data, dtype).reshape(shape)
            self.buffers[name] = Attachment(producer, fmt, slot, first, last, pixels)

    def __getitem__(self, name):
        return self.buffers[name].pixels

    def object_at(self, x, y):
        """Opaque NodeId at the pixel center for MSAA. Use doubled coordinates for SSAA."""
        row = int(self["object"][y, x])
        return self.objects[row - 1] if row else None

    @property
    def resident_bytes(self):
        """Logical bytes of distinct graph slots. Excludes staging, padding and buffers."""
        return sum({b.slot: b.pixels.nbytes for b in self.buffers.values()}.values())


class Renderer:
    """Use one instance per worker thread. Size arguments are (width, height)."""

    def __init__(self, scene="coupling"):
        self._session = Session(scene)

    @property
    def adapter(self):
        return self._session.adapter

    @property
    def stats(self):
        return self._session.stats()

    def load(self, scene):
        self._session.load(scene)

    def load_mesh(self, path):
        self._session.mesh(Path(path))

    def hex8(self, points, cells):
        """Load N×3 coordinates and zero-based M×8 connectivity in Gmsh Hex8 order."""
        xyz = np.asarray(points, dtype=np.float64)
        nodes = np.asarray(cells)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or nodes.ndim != 2 or nodes.shape[1] != 8:
            raise ValueError("expected (N, 3) points and (M, 8) cells")
        if nodes.dtype.kind not in "iu" or np.any(nodes < 0) or np.any(nodes >= len(xyz)):
            raise ValueError("expected zero-based integer node indices")
        self._session.hex8(xyz.tobytes(), nodes.astype(np.uint32, copy=False).tobytes())

    def cell_values(self, values, low, high):
        """Replace scalars without extracting the boundary again."""
        data = np.asarray(values, dtype=np.float32)
        if data.ndim != 1:
            raise ValueError("expected 1D cell values")
        self._session.values(data.tobytes(), low, high)

    def configure(self, **settings):
        """Keyword settings include mode, edges, aa or quality, exposure, ao and shadows."""
        self._session.configure(**settings)

    def lines(self, mode="mesh", *, width=1.0, hidden=False, crease=32.0, bias=3e-6, opacity=0.84):
        """Draw mesh, features or legacy lines. Full width is in output pixels."""
        self._session.lines(mode=mode, width=width, hidden=hidden, crease=crease, bias=bias, opacity=opacity)

    def seek(self, time):
        self._session.seek(time)

    def pick(self, x, y, size=(800, 600)):
        """Return (element label, nearest point label, world position), or None."""
        return self._session.pick(x, y, size)

    def orbit(self, dx, dy):
        self._session.orbit(dx, dy)

    def render(self, size=(800, 600)):
        data = self._session.render(size)
        return np.frombuffer(data, np.uint8).reshape(size[1], size[0], 4)

    def inspect(self, size=(800, 600)):
        return Frame(self._session.inspect(size))

    def profile(self, size=(800, 600)):
        """One warm GPU frame, in milliseconds by pass. Requires hardware timestamps."""
        return dict(self._session.profile(size))
