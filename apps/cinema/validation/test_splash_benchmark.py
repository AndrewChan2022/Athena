"""Check paired-study metrics independently of the GPU renderer."""
import unittest

import numpy as np

from validation.splash_benchmark import compare, verify_pairs


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        self.reference = np.full((7, 90, 160, 3), 100, dtype=np.uint8)
        self.control = self.reference.copy()
        self.control[3, 30:55, 60:95] = 120

    def test_tracks_error_relative_to_moving_reference(self):
        self.reference[:, 35:42] += np.array([0, 1, 2, 3, 4, 5, 0], dtype=np.uint8)[:, None, None, None]
        results = compare(self.control, self.reference.copy(), self.reference)
        self.assertEqual(results["crown"]["geometry"]["temporal_rmse"], 0.)
        self.assertGreater(results["crown"]["control"]["temporal_rmse"], 0.)
        self.assertEqual(results["crown"]["geometry"]["moving_rmse"], 0.)

    def test_rejects_mismatched_reference_mesh(self):
        spec = dict(count=1, first=82, shutter_times=5, series={"reference": {"samples": 240}})
        log = ("profile frame=82 wall_ms=9 triangles=100 exposure=1 shutter_times=5\n"
               "reference frame=82 spp=240 triangles=100\n")
        self.assertEqual(verify_pairs(log, spec), [100])
        with self.assertRaises(ValueError):
            verify_pairs(log.replace("240 triangles=100", "240 triangles=101"), spec)
        with self.assertRaises(ValueError):
            verify_pairs(log.replace("reference frame=82", "reference frame=83"), spec)

    def test_rejects_changed_endpoints_and_identical_control(self):
        with self.assertRaises(ValueError):
            compare(self.control, self.reference[:-1], self.reference)
        with self.assertRaises(ValueError):
            compare(self.control, self.reference, self.control)
        self.control[-1] = 70
        with self.assertRaises(ValueError):
            compare(self.control, self.reference, self.reference)


if __name__ == "__main__":
    unittest.main()
