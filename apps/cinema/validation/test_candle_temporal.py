"""Regression tests for the offline smoke pass."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from production.candle_temporal import Exposure, estimate, reconstruct, resolve


class SmokeReconstruction(unittest.TestCase):
    def test_no_previous_flame_or_occluded_detail_leaks(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "probe.png"
            color = np.full((32, 32, 3), [80, 50, 35], dtype=np.uint8)
            color[15, 15] += 3
            color[:8] = [55, 180, 245]
            self.assertTrue(cv2.imwrite(str(path), color))
            center = Exposure(path)
            previous = Exposure(path)
            following = Exposure(path)
            zero = np.zeros((32, 32, 2), dtype=np.float32)
            mismatch = np.full_like(zero, 8.)
            trust, _ = estimate(center, previous, zero, mismatch)
            self.assertLess(float(trust.max()), 1e-6)
            previous.detail[:8] = 255.
            result = resolve((previous, center, following), ((zero, zero), (zero, zero)))
            np.testing.assert_array_equal(result[:8], color[:8])
            self.assertLess(result[15, 15, 0], color[15, 15, 0])
            self.assertTrue(np.array_equal(center.image, color))

    def test_preserve_ridge_and_reject_isolated_sparkle(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "probe.png"
            image = np.full((48, 48, 3), [48, 32, 17], dtype=np.uint8)
            image[:, 24:] += 56
            self.assertTrue(cv2.imwrite(str(path), image))
            neighbor = Exposure(path)
            image[16, 12] += 6
            self.assertTrue(cv2.imwrite(str(path), image))
            center = Exposure(path)
            zero = np.zeros((48, 48, 2), dtype=np.float32)
            result = resolve((neighbor, center, neighbor), ((zero, zero), (zero, zero)))
            np.testing.assert_array_equal(result[:, 21:27], image[:, 21:27])
            self.assertLessEqual(int(result[16, 12, 0]), 50)

    def test_never_overwrite_input(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                reconstruct(Path(directory), Path(directory))


if __name__ == "__main__":
    unittest.main()
