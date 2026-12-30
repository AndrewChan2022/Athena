"""Detector scale, timing and input validation for the native candle shot."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from production.candle_delivery import (
    COUNT, FPS, HEIGHT, WIDTH, compare_ridges, compare_stability, measure, native_profiles,
    probe, summarize_folds,
)
from validation.candle_folds import profiles


class CandleDelivery(unittest.TestCase):
    def test_strips_cover_the_same_region_at_both_resolutions(self):
        reference = np.zeros((432, 768, 3), dtype=np.uint8)
        reference[16:160, 372:388] = 80
        reference[16:160, 406:422] = 65
        current = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        current[40:400, 930:970] = 80
        current[40:400, 1015:1055] = 65
        before = profiles(reference)
        after = native_profiles(current)
        self.assertEqual(after.shape, (36, 975))
        self.assertEqual(summarize_folds([after])["split_strips"], 36)
        self.assertEqual(compare_ridges(before, after)["retained_at_original_positions"], 36)

    def test_preservation_follows_the_original_ridges(self):
        earlier = np.zeros((1, 975))
        earlier[0, [307, 357]] = 80
        shifted = np.roll(earlier, 150, axis=1)
        self.assertEqual(summarize_folds([shifted])["split_strips"], 1)
        self.assertEqual(compare_ridges(earlier, shifted)["retained_at_original_positions"], 0)
        earlier[0, 357] = 0
        earlier[0, 331] = 80
        self.assertEqual(summarize_folds([earlier])["split_strips"], 0)

    def test_measures_added_brightness_change_separately_from_real_smoke_motion(self):
        before = {"mean_luma_48_to_95": [4., 9., 6.], "pair_rms_48_to_95": [1., 2.]}
        after = {"mean_luma_48_to_95": [5., 10., 7.], "pair_rms_48_to_95": [0.9, 1.9]}
        result = compare_stability(before, after)
        self.assertEqual(result["max_mean_luma_error"], 1.)
        self.assertEqual(result["max_frame_change_error"], 0.)
        self.assertEqual(result["pairs_with_lower_detail_rms"], 2)
        after["mean_luma_48_to_95"][1] += 2
        self.assertEqual(compare_stability(before, after)["max_frame_change_error"], 2.)

    def test_repeated_frame_is_rejected(self):
        image = np.ones((HEIGHT, WIDTH, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "repeated frame 1"):
            measure([image, image])

    @patch("production.candle_delivery.subprocess.check_output")
    def test_irregular_timestamps_fail_even_at_the_correct_average_rate(self, command):
        stream = {
            "width": WIDTH,
            "height": HEIGHT,
            "duration": "4",
            "avg_frame_rate": "24/1",
        }
        frames = [{"best_effort_timestamp_time": str(i / FPS)} for i in range(COUNT)]
        command.return_value = json.dumps({"streams": [stream], "frames": frames})
        self.assertTrue(probe(Path("clip.mp4"), "ffprobe")["cadence_verified"])
        frames[16] = frames[15]
        command.return_value = json.dumps({"streams": [stream], "frames": frames})
        with self.assertRaisesRegex(ValueError, "presentation timestamps"):
            probe(Path("clip.mp4"), "ffprobe")


if __name__ == "__main__":
    unittest.main()
