"""Regression checks for native-resolution visual comparisons."""
import unittest

import numpy as np

from validation.oak_photography import highlights, moving_edges, photograph


class PhotographyTest(unittest.TestCase):
    def test_highlight_area_and_border_rejection(self):
        patch = np.zeros((100, 160), dtype=np.uint8)
        patch[2:7, 0:6] = 255
        patch[12:16, 30:35] = 78
        patch[23:25, 38:40] = 99
        patch[53:58, 52:60] = 77
        patch[60:65, 50:140] = 255
        sizes, heights = highlights(patch)
        self.assertEqual(heights, [14])
        self.assertAlmostEqual(sizes[0], 2 * np.sqrt(20 / np.pi))

    def test_requires_native_rgb(self):
        with self.assertRaises(ValueError):
            photograph(np.zeros((1, 540, 960, 3), dtype=np.uint8))

    def test_moving_edge_error_excludes_static_content(self):
        target = np.zeros((7, 90, 160, 3), dtype=np.uint8)
        self.assertIsNone(moving_edges(target, target, target))
        for frame, pixels in enumerate(target):
            pixels[20:60, 60+frame:80+frame] = 200
        control = target.copy()
        control[3, 20:60, 63] = 0
        result = moving_edges(control, target, target)
        self.assertEqual(result["geometry"]["rmse"], 0.)
        self.assertGreater(result["control"]["rmse"], 0.)
        self.assertEqual(result["geometry"]["native_edge"], result["reference_edge"])

    def test_neutral_display_values(self):
        frame = np.full((1, 1080, 1920, 3), 105, dtype=np.uint8)
        result = photograph(frame)
        self.assertAlmostEqual(result["wood"]["mean"], 105, places=4)
        self.assertEqual(result["wood"]["vertical_contrast"], 0)
        self.assertEqual(result["highlights"]["counts"], [0])
        self.assertIsNone(result["highlights"]["median_diameter_px"])


if __name__ == "__main__":
    unittest.main()
