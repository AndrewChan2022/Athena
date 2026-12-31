import unittest

import numpy as np

from tealight_breakdown import measure


class BreakdownTests(unittest.TestCase):
    def setUp(self):
        self.spacing = np.array([0.02, 0.03, 0.01])
        z, y, x = np.indices((19, 18, 17))
        self.x = x * self.spacing[0]
        self.y = y * self.spacing[1]
        self.z = z * self.spacing[2]

    def test_planar_shear_has_no_stretching(self):
        field = np.stack((4 * self.z, self.x * 0, self.y * 0), axis=-1)
        stats = measure(field, self.spacing)
        self.assertAlmostEqual(stats["mean_spin_squared"], 16.)
        for key in ("nonplanar_fraction", "short_wave_ratio", "stretching_rate", "cross_band_rms"):
            self.assertAlmostEqual(stats[key], 0.)

    def test_linear_stretching_has_no_cross_band_term(self):
        field = np.stack((-self.x - self.y, self.x - self.y, 2 * self.z), axis=-1)
        stats = measure(field, self.spacing)
        self.assertAlmostEqual(stats["mean_spin_squared"], 4.)
        self.assertAlmostEqual(stats["nonplanar_fraction"], 1.)
        self.assertAlmostEqual(stats["stretching_rate"], 2.)
        self.assertAlmostEqual(stats["cross_band_rms"], 0.)

    def test_nonfinite_data_is_rejected(self):
        field = np.full((10, 10, 10, 3), np.nan)
        with self.assertRaises(ValueError):
            measure(field, self.spacing)
