"""Synthetic checks for foam window registration and variation measurements."""
import unittest

import numpy as np

from validation.foam_stability import SEEDS, locate, report


class FoamStabilityTest(unittest.TestCase):
    def setUp(self):
        self.clean = np.full((5, 432, 768, 3), 40, dtype=np.uint8)
        for i, frame in enumerate(self.clean):
            for x, y in SEEDS:
                frame[y-8:y+9, x+i-4:x+i+5] = 210

    def test_translation_without_flicker(self):
        control = self.clean.copy()
        # Add the pulse to the moving center so its centroid is unchanged.
        for i in range(1, len(control), 2):
            for x, y in SEEDS:
                control[i, y, x+i] = 255
        stats = report(control, self.clean)
        self.assertEqual(stats["transitions_improved"], 4)
        self.assertEqual(stats["pane_transitions_improved"], 48)
        self.assertLess(stats["rms"]["after"], 0.1 * stats["rms"]["before"])
        self.assertAlmostEqual(stats["centroid_step_rms"]["after"], 1.)

    def test_frozen_tracking_separates_one_noisy_window(self):
        control = self.clean.copy()
        x, y = SEEDS[0]
        control[2, y, x+2] = 245
        result = report(control, self.clean, self.clean)
        self.assertGreater(result["per_pane_rms"][0]["before"], 0.)
        self.assertEqual(result["per_pane_rms"][0]["after"], 0.)
        self.assertEqual(result["per_pane_native_edges"][1]["reduction_pct"], 0.)
        with self.assertRaisesRegex(ValueError, "Tracking dimensions"):
            report(control, self.clean, self.clean[1:])

    def test_color_only_pulse_and_held_out_frame_numbers(self):
        control = self.clean.copy()
        x, y = SEEDS[0]
        control[4, y, x+4] = (230, 190, 210)
        result = report(control, self.clean, first=2)
        self.assertEqual(result["frames"], 3)
        self.assertEqual(result["worst_transition_to_frame"], 3)
        self.assertEqual(result["channel_mean_rms"]["before"], 0.)
        self.assertGreater(result["chromatic_rms"]["before"], 0.)
        self.assertAlmostEqual(result["chromatic_rms"]["before"], result["rms"]["before"])
        with self.assertRaisesRegex(ValueError, "at least three"):
            report(control, self.clean, first=3)

    def test_rejects_a_missing_window(self):
        self.clean[3] = 0
        with self.assertRaisesRegex(ValueError, "Lost the window"):
            locate(self.clean, SEEDS[0], 1)

    def test_rejects_a_reused_clip(self):
        with self.assertRaisesRegex(ValueError, "different"):
            report(self.clean, self.clean.copy())


if __name__ == "__main__":
    unittest.main()
