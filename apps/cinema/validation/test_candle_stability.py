"""Diagnostic checks for the coupled flame sequence."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from validation.candle_folds import check_raw, check_spatial, matched_contrast, split_strips, verify_inputs
from PIL import Image
from validation.candle_stability import aspect, detail, luminous, measure, smoke_width, temporal_detail


class CandleMetrics(unittest.TestCase):
    def test_flame_includes_clipped_core_and_rejects_blue_smoke(self):
        rgb = np.zeros((30, 20, 3))
        rgb[1:25, 4:12] = [230, 110, 20]
        rgb[3:19, 6:9] = 255
        rgb[25:] = [66, 95, 165]
        self.assertEqual(aspect(luminous(rgb)), 3.)

    def test_horizontal_width_survives_gain_and_drift(self):
        rgb = np.zeros((12, 60, 3))
        rgb[:, 20:29] = [60, 80, 104]
        self.assertAlmostEqual(smoke_width(rgb), 9.)
        self.assertAlmostEqual(smoke_width(np.roll(rgb * 0.5, 7, axis=1)), 9.)
        with self.assertRaises(ValueError):
            smoke_width(rgb * 0.)

    def test_detail_ignores_uniform_exposure_change(self):
        ramp = np.arange(120).reshape(12, 10)
        np.testing.assert_array_equal(detail(ramp), detail(ramp + 20))
        ramp[5, 6] += 30
        self.assertEqual(detail(ramp)[4, 5], 30)

    def test_temporal_detail_preserves_the_shared_bright_mask(self):
        plume = np.full((3, 8, 8), 30., dtype=np.float32)
        self.assertEqual(temporal_detail(plume)["post_gust_plume_detail_rms"], 0.)
        plume[1, 4, 4] += 12.
        self.assertGreater(temporal_detail(plume)["post_gust_plume_detail_rms"], 0.)
        plume[1] = 0.
        with self.assertRaises(ValueError):
            temporal_detail(plume)

    def test_static_grain_is_visible_only_to_spatial_measurement(self):
        plume = np.full((3, 8, 8), 30., dtype=np.float32)
        key = "post_gust_spatial_detail_rms"
        self.assertEqual(temporal_detail(plume)[key], 0.)
        plume[:, 4, 4] += 12.
        metrics = temporal_detail(plume)
        # Center residual 12 and four neighbors at -3 over 36 interior pixels.
        self.assertAlmostEqual(metrics[key], np.sqrt(5.), places=6)
        self.assertEqual(metrics["post_gust_plume_detail_rms"], 0.)

    def test_split_strips_require_a_valley(self):
        image = np.zeros((432, 768, 3), dtype=np.float32)
        image[:, 375:390] = 80.
        self.assertEqual(split_strips(image), 0)
        image[:, 405:420] = 60.
        self.assertEqual(split_strips(image), 36)
        before = image.copy()
        image[:, 390:405] = 55.
        self.assertEqual(split_strips(image), 0)
        values = matched_contrast(before, image)
        self.assertEqual(len(values), 36)
        self.assertTrue(all(old > 0.2 and new < 0.2 for old, new in values))

    def test_grain_comparison_requires_folds_and_both_raw_improvements(self):
        previous = {
            "post_gust_spatial_detail_rms": 3.,
            "post_gust_plume_detail_rms": 4.,
            "frames_with_four_or_more_split_strips": 16,
        }
        current = dict(previous)
        comparison = {"current": {"beauty": current}, "previous": {"beauty": previous}}
        with self.assertRaises(ValueError):
            check_raw(comparison)
        current["post_gust_spatial_detail_rms"] = 2.
        with self.assertRaises(ValueError):
            check_raw(comparison)
        current["post_gust_plume_detail_rms"] = 3.
        check_raw(comparison)
        current["frames_with_four_or_more_split_strips"] = 15
        with self.assertRaises(ValueError):
            check_raw(comparison)

    def test_spatial_check_protects_folds_within_each_sequence(self):
        previous = {
            "post_gust_spatial_detail_rms": 0.5,
            "post_gust_plume_detail_rms": 0.6,
            "frames_with_four_or_more_split_strips": 2,
            "split_strips_48_to_79": [4, 8],
        }
        current = dict(previous)
        current["post_gust_spatial_detail_rms"] = 0.3
        current["post_gust_plume_detail_rms"] = 0.4
        comparison = {
            "current": {"spatial_only": current},
            "previous": {"spatial_only": previous},
            "matched_folds": {"reference_strips": 12, "retained_at_original_positions": 12},
        }
        check_spatial(comparison)
        comparison["matched_folds"]["retained_at_original_positions"] = 11
        with self.assertRaisesRegex(ValueError, "earlier ridge positions"):
            check_spatial(comparison)
        current["split_strips_48_to_79"] = [4, 7]
        with self.assertRaisesRegex(ValueError, "Fewer spatially reconstructed strips"):
            check_spatial(comparison)

    def test_spatial_check_rejects_changed_input_pixels(self):
        with TemporaryDirectory() as root:
            paths = [Path(root) / label for label in ("a", "b")]
            for i, directory in enumerate(paths):
                (directory / "unfiltered").mkdir(parents=True)
                image = Image.new("RGB", (1, 1), (10, 10, 10 + i))
                image.save(directory / "unfiltered" / "candle-048.png")
            with self.assertRaisesRegex(ValueError, "Raw inputs differ at frame 48"):
                verify_inputs(*paths)

    def test_missing_frames_are_rejected(self):
        with TemporaryDirectory() as empty:
            with self.assertRaises(ValueError):
                measure(Path(empty))


if __name__ == "__main__":
    unittest.main()
