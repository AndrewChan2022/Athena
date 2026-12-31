"""Tests for the shot-specific airflow estimator."""
import unittest

import numpy as np

from validation.fit_tealight import FRAMES, TRAIN, observe, residual, step_at


class AirflowTest(unittest.TestCase):
    def test_motion_and_empty_frame(self):
        frames = np.zeros((len(FRAMES), 238, 368, 3), dtype=np.uint8)
        frames[1, 172:190, 270:290, 2] = 50
        frames[2, 172:190, 230:250, 2] = 50
        features, mass = observe(frames)
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(mass[0], 0.)
        self.assertAlmostEqual((features[1, 0] - features[2, 0]) * 27., 40., delta=0.5)

    def test_held_out_positions_and_velocities_cannot_affect_fit(self):
        reference = np.zeros((len(FRAMES), 18))
        measured = reference.copy()
        reference[~TRAIN] = 17.
        target = reference, np.full(len(FRAMES), 5000.)
        self.assertFalse(residual(measured, target, TRAIN).any())
        self.assertTrue(residual(measured, target, ~TRAIN).any())

    def test_step_respects_limits_and_unobservable_control(self):
        initial = np.array([0.5, -0.4, 0.1, 0.3, 0.2])
        matrix = np.diag([10., 10., 0., 1., 1.])
        error = np.array([-30., 30., -1., 1., -1.])
        next_point = step_at(initial, error, matrix)
        np.testing.assert_array_equal(next_point[:3], [1., -1., 0.1])
        self.assertLess(np.linalg.norm(error + matrix @ (next_point - initial)), np.linalg.norm(error))
