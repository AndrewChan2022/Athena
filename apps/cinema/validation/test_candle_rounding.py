"""Regression tests for the offline, two-sided smoke rounding pass."""
import unittest

import numpy as np

from production.candle_finish import LUMA, Smoke
from production.candle_playback import faint_support, rounding_kernel, smoke_target
from validation.candle_playback_check import BrightnessAudit
from production.candle_rounding import Exposure, connect, refine


def sequence(targets):
    frames = []
    previous = None
    for target in targets:
        tint = np.minimum(target, 8.)
        current = Smoke(np.stack((target + tint, target, target - tint), axis=2))
        values = np.rint(target).astype(np.uint8)
        frames.append(Exposure(target, current.mask, values))
        if previous is not None:
            connect(frames, previous, current)
        previous = current
    refine(frames, rounding_kernel(2.6))
    return frames


class TwoSidedRounding(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((112, 152), dtype=np.float32)
        self.luma = 35. + 5. * np.sin(x * 0.08) + 3. * np.cos(y * 0.1)

    def test_faint_support_excludes_uncovered_and_bright_pixels(self):
        mask = np.array([0., 0.02, 0.35, 0.85, 0.1, 0.85], dtype=np.float32)
        luma = np.array([8., 8., 8., 9., 20., 60.], dtype=np.float32)
        result = faint_support(luma, mask)
        np.testing.assert_array_equal(result[[0, 1, 4, 5]], mask[[0, 1, 4, 5]])
        self.assertGreater(result[2], 0.75)
        self.assertTrue(np.all(result >= mask))
        self.assertTrue(np.all(result <= 1.))

    def test_faint_coverage_tapers_continuously(self):
        luma = np.linspace(5., 26., 128, dtype=np.float32)
        mask = np.full_like(luma, 0.4)
        coverage = faint_support(luma, mask)
        self.assertTrue(np.all(np.diff(coverage) <= 0.))
        self.assertLess(float(np.max(abs(np.diff(coverage)))), 0.04)
        self.assertGreater(float(coverage[0]), 0.75)
        self.assertAlmostEqual(float(coverage[-1]), 0.4)

    def test_faint_smoothing_does_not_apply_extra_ridge_contrast(self):
        # A parabola has no uncompensated fine detail in the interior.
        # New support must not scale the broader curvature correction.
        _, x = np.indices((144, 192), dtype=np.float32)
        luma = 8. + 0.005 * (x - 96.) ** 2
        mask = np.full_like(luma, 0.35)
        prior = smoke_target(luma, mask)
        current = smoke_target(luma, mask, faint_support(luma, mask))
        np.testing.assert_allclose(current[72, 75:115], prior[72, 75:115], atol=0.001)

    def test_weak_tint_enables_motion_only_for_cool_smoke(self):
        for pixel, supported in (((17., 9., 5.), True), ((9., 9., 9.), False), ((5., 9., 17.), False)):
            image = np.full((96, 128, 3), pixel, np.float32)
            smoke = Smoke(image)
            support = faint_support(image @ LUMA, smoke.mask)
            self.assertEqual(bool(support[48, 64] > 0.75), supported)
            np.testing.assert_array_equal(support[:, 0], 0.)

    def test_held_pair_stays_identical_between_moving_neighbors(self):
        frames = sequence([self.luma - 1., self.luma, self.luma.copy(), self.luma + 1.])
        np.testing.assert_array_equal(frames[1].values, frames[2].values)
        np.testing.assert_array_equal(frames[1].values, np.rint(self.luma))

    def test_no_neighbor_support_keeps_the_original_codes(self):
        empty = np.zeros_like(self.luma)
        for frame in sequence([self.luma, empty, self.luma + 0.5]):
            np.testing.assert_array_equal(frame.values, np.rint(frame.target))

    def test_brightness_groups_are_selected_from_prior_playback(self):
        old = np.full((688, 1613, 3), 9, dtype=np.uint8)
        old[:, 900:1200] = 25
        old[:, 1200:] = 60
        new = old.copy()
        old[160, 700] += 2
        old[160, 1000] += 2
        old[160, 1400] += 2
        audit = BrightnessAudit()
        constant = np.full_like(new, 2)
        audit.add((new, constant))
        audit.add((old, constant))
        measured = audit.report()
        faint = audit.faint_report()
        self.assertEqual(faint["pairs_improved"], 1)
        self.assertGreater(faint["mean_luma"][0], 8.)
        self.assertEqual(faint["mean_luma"][1], 2.)
        for group in ("faint", "middle", "bright"):
            self.assertGreater(measured[group]["before"], 0.)
            self.assertEqual(measured[group]["after"], 0.)
        total = sum(group["samples"] for group in measured.values())
        self.assertEqual(total, 648 * 1073)

    def test_single_frame_needs_no_flow(self):
        frame, = sequence([self.luma])
        np.testing.assert_array_equal(frame.values, np.rint(self.luma))

    def test_adjustments_are_bounded_repeatable_and_masked(self):
        targets = [self.luma + offset for offset in (-0.2, 0., 0.2)]
        first = sequence(targets)
        second = sequence(targets)
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a.values, b.values)
            self.assertEqual(a.values.dtype, np.uint8)
            self.assertLessEqual(float(np.max(np.abs(a.values - a.target))), 1.351)
            plane = np.full_like(a.values, 222)
            a.apply(plane)
            np.testing.assert_array_equal(plane[a.mask == 0.], 222)
            np.testing.assert_array_equal(plane[a.mask > 0.], a.values[a.mask > 0.])
        self.assertTrue(np.any(first[1].values != np.rint(self.luma)))
