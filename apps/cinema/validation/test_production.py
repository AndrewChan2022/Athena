"""Run with Pillow and a release RT build of cinema."""
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageChops, ImageStat

from production.jobs import BINARY, SHOTS, digest, exclusive


@unittest.skipUnless(BINARY.is_file(), "requires a release RT build and Vulkan ray queries")
class ProductionTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def invoke(self, *args, error=None):
        result = subprocess.run([sys.executable, "-m", "production.jobs",
                                 *args, "--root", self.root], capture_output=True,
                                text=True, encoding="utf8", errors="replace")
        if error is None:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stdout + result.stderr)
        return result.stdout

    def render(self, *args, **kwargs):
        return self.invoke("render", "--width", "320", "--samples", "8", "--times", "4",
                           *args, **kwargs)

    def test_repair_and_storage(self):
        selection = ("--shots", "impact", "--end", "4")
        self.render(*selection, "--reserve-mib", "1000000000", error="Storage reserve")
        self.assertFalse(list((self.root / "frames").iterdir()))
        self.render(*selection)
        files = self.root / "frames"
        first = files / "impact-000.png"
        timestamp = first.stat().st_mtime_ns
        self.assertNotIn("Rendering", self.render(*selection))
        self.render(*selection, "--space", "srgb", error="Different render settings")
        self.invoke("assemble", error="Missing or damaged impact-004")
        bad = files / "impact-001.exr"
        good = digest(bad)
        with bad.open("r+b") as stream:
            stream.write(b"oops")
        (files / "impact-003.png").unlink()
        self.invoke("verify", *selection, error="damaged impact-001")
        output = self.render(*selection)
        self.assertIn("impact 1..2", output)
        self.assertIn("impact 3..4", output)
        self.assertEqual(timestamp, first.stat().st_mtime_ns)
        self.assertEqual(good, digest(bad))
        self.invoke("verify", *selection)
        with exclusive(self.root):
            self.invoke("verify", *selection, error="Error")

    def test_full_channels_seek_and_cache_repair(self):
        selection = ("--shots", "hammer", "--first", "36", "--end", "39", "--channels", "full")
        self.render(*selection)
        cache = self.root / "cache/hammer.bin"
        cache_hash = digest(cache)
        cache.write_bytes(b"broken")
        path = self.root / "frames/hammer-038.exr"
        original = digest(path)
        path.unlink()
        previous = path.with_name("hammer-037.exr")
        timestamp = previous.stat().st_mtime_ns
        self.render(*selection)
        self.assertEqual(timestamp, previous.stat().st_mtime_ns)
        self.assertEqual(original, digest(path))
        self.assertEqual(cache_hash, digest(cache))

    def test_random_access(self):
        self.render("--first", "40", "--end", "43")
        expected = {}
        for name in SHOTS:
            path = self.root / "frames" / f"{name}-042.png"
            if name == "splash":
                with Image.open(path) as image:
                    splash = image.copy()
            expected[path] = digest(path)
            path.unlink()
        self.render("--first", "42", "--end", "43")
        for path, original in expected.items():
            with self.subTest(shot=path.name):
                if path.name.startswith("splash-"):
                    # Atomic insertion into particle bins can change floating-point
                    # summation order. Compare decoded values in 8-bit RGB levels.
                    with Image.open(path) as replay:
                        difference = ImageChops.difference(splash, replay)
                    stats = ImageStat.Stat(difference)
                    rms = math.sqrt(sum(stats.sum2) / sum(stats.count))
                    print(f"FLIP seek RGB RMS {rms:.5f}")
                    self.assertLess(rms, 0.25)
                else:
                    self.assertEqual(digest(path), original)


if __name__ == "__main__":
    unittest.main()
