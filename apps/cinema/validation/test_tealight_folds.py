"""Contour matching, partition isolation and bounded calibration."""
import unittest

import numpy as np

from validation import fit_tealight_folds as fit
from validation.tealight_folds import contours


class SheetTest(unittest.TestCase):
    def test_flat_patch_is_silent(self):
        result = contours(np.full((1, 128, 256), 18., dtype=np.float32))
        for signal in result.values():
            self.assertFalse(signal.any())

    def test_contour_curvature_distinguishes_a_roll_from_straight_smoke(self):
        y, x = np.indices((128, 256))
        distance = np.hypot(x - 128., y - 64.) - 32.
        stripe = np.clip(18. + (64. - y) * 2., 0., 36.)
        roll = np.clip(18. - distance * 2., 0., 36.)
        result = contours(np.stack([stripe, roll]))
        self.assertGreater(result["outline"][0].max(), 0.)
        self.assertGreater(result["curvature"][1].sum(), result["curvature"][0].sum())

    def test_sharp_ridge_has_more_contrast(self):
        y = np.arange(128)[:, None] - 64.
        strips = [36. * np.exp(-(y / width) ** 2) for width in (2., 12.)]
        ridge = contours(np.repeat(np.stack(strips), 256, axis=2))["ridge"]
        self.assertGreater(np.linalg.norm(ridge[0]), np.linalg.norm(ridge[1]))

    def test_closing_frame_has_no_influence_on_reserved_scores(self):
        n = len(fit.TRAIN)
        positions = np.zeros((n, 18))
        shape = {name: np.zeros((n, 4)) for name in ("outline", "curvature", "ridge")}
        reference = ((positions.copy(), np.ones(n)), shape)
        positions[-1, 0] = 1.
        candidate = ((positions, np.ones(n)), shape)
        self.assertEqual(sum(fit.scores(candidate, reference, ~fit.TRAIN).values()), 0.)
        self.assertGreater(fit.scores(candidate, reference, fit.TRAIN)["closing"], 0.)

    def test_optimizer_selects_measured_minimum(self):
        costs = []

        def evaluate(x):
            self.assertTrue(np.all(np.abs(x) <= 1.))
            diff = x - np.linspace(-0.7, 0.85, 6)
            costs.append(fit.motion.loss(diff))
            return diff

        index = fit.calibrate(evaluate)
        self.assertEqual(costs[index], min(costs))
        self.assertLess(costs[index], costs[0] * 0.1)
