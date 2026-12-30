import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from prism import Renderer, scenes
from prism.regression import compare, record


class GpuTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.renderer = Renderer()

    def test_observability(self):
        r = self.renderer
        self.assertIn("coupling", scenes())
        r.load("coupling")
        frame = r.inspect((201, 141))
        self.assertEqual(frame["object"].shape, (141, 201))
        self.assertEqual(frame["ms_color"].shape, (282, 402, 4))
        self.assertEqual(frame["ms_depth"].shape, (282, 402))
        self.assertEqual(frame["object"].dtype, np.uint32)
        self.assertEqual(frame["normal"].dtype, np.float16)
        self.assertIsNone(frame.object_at(0, 0))
        self.assertGreater(frame.resident_bytes, frame["ms_color"].nbytes)
        np.testing.assert_array_equal(r.render((201, 141)), frame["output"])
        r.orbit(5, 7)
        r.render((201, 141))
        self.assertEqual(r.stats["geometry_bytes"], 0)
        r.configure(quality="balanced")
        balanced = r.inspect((201, 141))
        self.assertEqual(balanced["object"].shape, (141, 201))
        self.assertTrue(balanced.resident_bytes < sum(b.pixels.nbytes for b in balanced.buffers.values()))
        with self.assertRaises(ValueError):
            r.configure(quality="ultra", aa="fxaa")
        r.configure(aa="ssaa4")
        high = r.inspect((201, 141))
        self.assertEqual(high["object"].shape, (282, 402))
        self.assertEqual(high["output"].shape, (141, 201, 4))

    def test_forward_mixed_pixels_resolve_in_linear_light(self):
        r = self.renderer
        r.load("coupling")
        r.configure(aa="msaa4", exposure=1.0, edges=0)
        frame = r.inspect((321, 239))
        tiles = frame["ms_color"].astype(np.float32).reshape(239, 2, 321, 2, 4)
        # Isolate internal boundaries where all four samples use the studio curve.
        opaque = (tiles[..., 3] == 1).all(axis=(1, 3))
        rgb = tiles[..., :3]
        mapped = rgb * (2.51 * rgb + 0.03) / (rgb * (2.43 * rgb + 0.59) + 0.14)
        light = np.clip(mapped, 0, 1)
        mixed = opaque & (np.ptp(light, axis=(1, 3)).max(axis=2) > 0.1)
        self.assertGreater(mixed.sum(), 100)
        expected = light.mean(axis=(1, 3))[mixed]
        codes = frame["output"][..., :3][mixed].astype(np.float32) / 255
        actual = np.where(codes <= 0.04045, codes / 12.92, ((codes + 0.055) / 1.055) ** 2.4)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0.005)

    def test_agent_detects_display_change(self):
        r = self.renderer
        r.load("coupling")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "frame.npz"
            record(r.inspect((160, 120)), path)
            self.assertTrue(compare(r.inspect((160, 120)), path)["ok"])
            r.configure(exposure=1.6)
            report = compare(r.inspect((160, 120)), path)
            self.assertEqual(report["first_pass"], "Forward resolve")
            r.configure(ao=False)
            self.assertEqual(compare(r.inspect((160, 120)), path)["first_pass"], "layout")

    def test_line_styles(self):
        r = self.renderer
        r.load("grid")
        r.configure(aa="fxaa")
        r.lines(width=0.6)
        full = r.inspect((321, 239))
        self.assertEqual(full["lines"].shape, (239, 321, 4))
        self.assertGreater(full["lines"][..., 0].sum(), 0)
        r.lines("features", width=0.6, hidden=True)
        features = r.inspect((321, 239))
        self.assertGreater(features["lines"][..., 1].sum(), 0)
        np.testing.assert_array_equal(full["surface"], features["surface"])
        r.lines("legacy", width=0.6)
        self.assertNotIn("lines", r.inspect((321, 239)).buffers)
        with self.assertRaises(ValueError):
            r.lines(width=-1)

    def test_hex8(self):
        r = self.renderer
        points = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
        r.hex8(points, [range(8)])
        r.configure(edges=0, aa="ssaa4")
        r.cell_values([0.1], 0, 1)
        first = r.render((101, 101))
        r.cell_values([0.9], 0, 1)
        second = r.render((101, 101))
        self.assertEqual(r.stats["allocations"], 0)
        self.assertFalse(np.array_equal(first, second))
        self.assertEqual(r.inspect((101, 101))["object"].shape, (101, 101))
        with self.assertRaises(ValueError):
            r.hex8(points, [[0] * 8])
        with self.assertRaises(ValueError):
            r.cell_values([np.nan], 0, 1)
        with self.assertRaises(ValueError):
            r.hex8(points, [range(1, 9)])
