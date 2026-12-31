import unittest

import numpy as np

from tealight_rollup import statistics
from tealight_transport import X0, Y0


class RollUpTests(unittest.TestCase):
    def test_pixel_centers_and_population_spread(self):
        mask = np.array([[False, True, False, True]])
        ref = np.array([[True, True, False, False]])
        stats = statistics(mask, ref)
        self.assertEqual(stats["center_x"], X0 + 2.5)
        self.assertEqual(stats["center_y"], Y0 + 0.5)
        self.assertEqual(stats["spread_x"], 1.)
        self.assertEqual(stats["iou"], 1. / 3.)

    def test_no_visible_smoke_has_no_center(self):
        empty = np.zeros((3, 7), dtype=bool)
        stats = statistics(empty, empty)
        self.assertIsNone(stats["center_x"])
        self.assertIsNone(stats["iou"])
        self.assertEqual(statistics(empty, ~empty)["iou"], 0.)
