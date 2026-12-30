"""Guard timing interpolation and blue afterglow classification."""
import unittest

import numpy as np

from validation.candle_extinction import check, crossing, measure


class Extinction(unittest.TestCase):
    def test_fractional_crossing_on_uneven_timestamps(self):
        times = np.array([0.002, 0.037, 0.069, 0.102])
        curve = np.array([1., 0.8, 0.4, 0.])
        self.assertAlmostEqual(crossing(times, curve, 0.5), 0.061)
        with self.assertRaises(ValueError):
            crossing(times, curve, -0.1)

    def test_blue_afterglow_excludes_cool_smoke(self):
        frames = np.zeros((9, 10, 10, 3), dtype=np.uint8)
        frames[:3] = [230, 150, 30]
        frames[3, :5] = [230, 150, 30]
        frames[4:] = [30, 53, 90]
        times = np.arange(9) * 0.04
        clean = measure(times, frames)
        self.assertAlmostEqual(clean["fade_ms"], 64.)
        self.assertEqual(clean["blue_after_ten_percent_frames"], 0)
        frames[5, 2] = [12, 31, 90]
        flash = measure(times, frames)
        self.assertEqual(flash["blue_after_ten_percent_peak"], 10)
        self.assertEqual(flash["blue_after_ten_percent_frames"], 1)
        check({"reference": clean, "current": clean})
        with self.assertRaises(ValueError):
            check({"reference": clean, "current": flash})
        with self.assertRaises(ValueError):
            check({"reference": clean, "current": dict(clean, fade_ms=130.)})
        with self.assertRaises(ValueError):
            measure(times[::-1], frames)


if __name__ == "__main__":
    unittest.main()
