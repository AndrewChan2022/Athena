"""Regression checks for the calibrated tea-light image window."""
import unittest

import numpy as np

from validation.tealight import smoke_footprint


class SmokeVisibilityTests(unittest.TestCase):
    def test_mask_thresholds_and_timing(self):
        clip = np.zeros((96, 432, 768, 3), dtype=np.uint8)
        clip[67, :, :, 2] = 250
        clip[95, 110:200, 100:120, 2] = 25
        clip[95, 110:120, 100:120, 2] = 41
        clip[95, 190:, 380:, 2] = 255
        clip[95, :, :, :2] = 255
        result = smoke_footprint(clip)
        self.assertEqual(result["16"]["area"], [0] * 27 + [1800])
        self.assertEqual(result["16"]["upper"][-1], 1600)
        self.assertEqual(result["16"]["late_area"], 300.)
        self.assertEqual(result["25"]["area"][-1], 200)
        self.assertEqual(result["40"]["area"][-1], 200)

    def test_wrong_camera_format(self):
        with self.assertRaises(ValueError):
            smoke_footprint(np.zeros((28, 432, 768, 3), dtype=np.uint8))
