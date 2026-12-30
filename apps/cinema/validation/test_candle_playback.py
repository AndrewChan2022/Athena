"""Checks for 8-bit candle video conversion and contrast preservation."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from production.candle_delivery import HEIGHT, WIDTH
from production.candle_finish import Smoke
from production.candle_playback import RoundingHistory, encode, quantize_smoke, refine_luma, smoke_target
from validation.candle_playback_check import check


class Playback(unittest.TestCase):
    def test_rounding_is_bounded_repeatable_and_respects_support(self):
        rng = np.random.default_rng(3708)
        image = rng.uniform(0., 255., (73, 85)).astype(np.float32)
        mask = np.ones_like(image)
        mask[:, :20] = 0.
        result = quantize_smoke(image, mask)
        self.assertEqual(result.dtype, np.uint8)
        self.assertLessEqual(float(np.max(abs(image - result))), 0.841)
        np.testing.assert_array_equal(result[:, :20], np.rint(image[:, :20]))
        np.testing.assert_array_equal(result, quantize_smoke(image, mask))

    def test_constant_fields_and_supported_ramps(self):
        image = np.tile(np.arange(100, dtype=np.float32), (54, 1))
        mask = np.ones_like(image)
        np.testing.assert_array_equal(quantize_smoke(image, mask), image)
        image.fill(38.23)
        np.testing.assert_array_equal(quantize_smoke(image, mask), 38)

    def test_only_modify_cool_smoke_in_luma_plane(self):
        image = np.full((HEIGHT, WIDTH, 3), [12, 40, 120], dtype=np.uint16) * 257
        image[120:300, 860:960] = np.array([96, 68, 52]) * 257
        data = np.full((HEIGHT * 3 // 2, WIDTH), 128, np.uint8)
        refine_luma(data[:HEIGHT], image)
        mask = np.zeros_like(data, dtype=bool)
        mask[120:300, 860:960] = True
        np.testing.assert_array_equal(data[~mask], 128)
        self.assertTrue((data[mask] < 100).all())

    def test_held_exposure_does_not_flicker(self):
        y, x = np.indices((144, 128), dtype=np.float32)
        luma = 38. + 12. * np.sin(x * .08) + 6. * np.cos(y * .07)
        smoke = Smoke(np.stack((luma + 8., luma, luma - 8.), axis=2))
        history = RoundingHistory()
        first = history.resolve(luma, smoke.mask, smoke)
        for _ in range(4):
            np.testing.assert_array_equal(history.resolve(luma, smoke.mask, smoke), first)

    def test_only_trusted_motion_can_adjust_rounding(self):
        y, x = np.indices((72, 108), dtype=np.float32)
        coords = np.stack((x, y), axis=2)
        history = RoundingHistory()
        history.error = np.cos(x)
        history.band = np.sin(y)
        valid = x > 50
        correction = history.correction(-history.band, coords, valid)
        np.testing.assert_array_equal(correction[~valid], 0.)
        self.assertGreater(float(np.max(np.abs(correction))), 0.25)
        self.assertLessEqual(float(np.max(np.abs(correction))), 0.320001)

    def test_disappearing_smoke_clears_residuals(self):
        history = RoundingHistory()
        for level in (38.3, 0., 42.7):
            luma = np.full((96, 80), level, dtype=np.float32)
            tint = min(level, 9.)
            smoke = Smoke(np.stack((luma + tint, luma, luma - tint), axis=2))
            actual = history.resolve(luma, smoke.mask, smoke)
            np.testing.assert_array_equal(actual, np.rint(luma))
            if level == 0.:
                np.testing.assert_array_equal(history.error, 0.)

    def test_ridge_correction_preserves_flat_and_protected_regions(self):
        y, x = np.indices((140, 180), dtype=np.float32)
        luma = 35. + 4. * np.cos(x * 0.1) + np.sin(y * 0.08)
        mask = (x > 40).astype(np.float32)
        result = smoke_target(luma, mask)
        np.testing.assert_array_equal(result[mask == 0], luma[mask == 0])
        self.assertGreater(result[64, 63] - result[64, 94], luma[64, 63] - luma[64, 94])
        luma.fill(37.5)
        np.testing.assert_allclose(smoke_target(luma, mask), luma, atol=0.0001)

    def test_incomplete_frame_set_preserves_existing_clip(self):
        with TemporaryDirectory() as folder:
            source = Path(folder)
            target = source / "previous.mp4"
            target.write_bytes(b"prior")
            with self.assertRaisesRegex(ValueError, "96 consecutive"):
                encode(source, target, "ffmpeg")
            self.assertEqual(target.read_bytes(), b"prior")

    def test_reject_missing_valley_even_when_motion_improves(self):
        report = {"previous_aligned_rms": 0.2, "current_aligned_rms": 0.19}
        for key in ("previous_to_current", "raw_to_current", "spatial_to_current"):
            report[key] = {"reference_strips": 8, "retained_at_original_positions": 8}
        check(report)
        report["previous_to_current"]["retained_at_original_positions"] = 7
        with self.assertRaisesRegex(ValueError, "previous_to_current"):
            check(report)
        report["previous_to_current"]["retained_at_original_positions"] = 8
        report["current_aligned_rms"] = 0.21
        with self.assertRaisesRegex(ValueError, "Motion-aligned"):
            check(report)
