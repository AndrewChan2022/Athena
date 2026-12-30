"""Tests for full-resolution offline reconstruction of candle smoke."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from validation.candle_motion_check import check
from production.candle_finish import LUMA, Smoke, quantize, reconstruct, resolve_smoke, transport


class SmokeFinish(unittest.TestCase):
    def setUp(self):
        self.plume = np.full((96, 128, 3), [86, 58, 36], dtype=np.uint8)
        self.zero = np.zeros((96, 128, 2), dtype=np.float32)

    def test_no_light_leaks_from_a_disoccluded_frame(self):
        center = Smoke(self.plume)
        other = Smoke(self.plume)
        other.band[:] = 10.
        inconsistent = np.full_like(self.zero, 20.)
        weight, _ = transport(center, other, self.zero, inconsistent)
        self.assertLess(weight.max(), 1e-6)
        result = resolve_smoke(center, [(other, self.zero, inconsistent)])
        np.testing.assert_allclose(result, center.image, atol=0.001)

    def test_preserve_warm_light_and_unrelated_silhouettes(self):
        self.plume[40:50, 50:60] = [15, 80, 235]
        center = Smoke(self.plume)
        result = resolve_smoke(center, [])
        np.testing.assert_array_equal(result[40:50, 50:60], self.plume[40:50, 50:60])
        np.testing.assert_array_equal(result[-1], self.plume[-1])

    def test_coherent_valley_and_isolated_grain(self):
        x = np.arange(128)
        shape = 28 * (np.exp(-((x - 44) / 9) ** 2) + np.exp(-((x - 84) / 9) ** 2))
        self.plume += shape.astype(np.uint8)[None, :, None]
        clean = Smoke(self.plume)
        self.plume[48, 44] += 4
        center = Smoke(self.plume)
        result = resolve_smoke(center, [(clean, self.zero, self.zero)])
        self.assertGreater(result[48, 44, 1] - result[48, 64, 1], 24.)
        self.assertLess(abs(result[48, 44, 1] - result[47, 44, 1]), 1.)
        self.assertTrue(np.all(result >= 0.) and np.all(result <= 255.))

    def test_rounding_does_not_increase_joint_error(self):
        colors = np.random.default_rng(9).uniform(0., 255., self.plume.shape).astype(np.float32)
        colors[0] = self.plume[0]

        def cost(value):
            error = colors - value
            return np.sum(error ** 2, axis=2) + (error @ LUMA) ** 2

        display = quantize(colors)
        np.testing.assert_array_equal(display[0], self.plume[0])
        self.assertTrue(np.all(cost(display) <= cost(np.rint(colors)) + 1e-5))

    def test_no_trade_of_fold_contrast_for_less_variation(self):
        result = {
            "spatial_to_main10": {"reference_strips": 8, "retained_at_original_positions": 7},
            "aligned_rms": {"source": 0.23, "main10": 0.15},
        }
        with self.assertRaisesRegex(ValueError, "Lost an original smoke fold"):
            check(result)
        result["spatial_to_main10"]["retained_at_original_positions"] = 8
        check(result)
        result["aligned_rms"]["main10"] = 0.24
        with self.assertRaisesRegex(ValueError, "motion-aligned variation"):
            check(result)

    def test_separate_output_and_complete_input_required(self):
        with TemporaryDirectory() as root:
            path = Path(root)
            with self.assertRaisesRegex(ValueError, "separate"):
                reconstruct(path / "rgb8", path)
            with self.assertRaisesRegex(ValueError, "96 consecutive"):
                reconstruct(path, path / "output")
