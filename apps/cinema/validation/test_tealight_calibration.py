"""Window-level calibration regressions for the returning puff."""
import unittest
import numpy as np

from unittest.mock import patch

from calibrate_tealight import pilot_command, score


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.camera = np.zeros((3, 432, 768, 3), dtype=np.uint8)
        self.camera[1:, 135:165, 190:225, 2] = 70

    def test_registration_and_missing_smoke(self):
        exact = score(self.camera, self.camera)
        shifted = score(np.roll(self.camera, 15, axis=2), self.camera)
        missing = score(np.zeros_like(self.camera), self.camera)
        self.assertEqual(exact["loss"], 0.)
        self.assertEqual(exact["iou"], 1.)
        self.assertEqual(shifted["position"], 15.)
        self.assertLess(shifted["loss"], missing["loss"])

    def test_equal_centers_can_hide_shape_error(self):
        altered = self.camera.copy()
        altered[1:, 135:165, 196:219, 2] = 0
        result = score(altered, self.camera)
        self.assertEqual(result["position"], 0.)
        self.assertGreater(result["loss"], 0.)

    def test_empty_camera_is_invalid(self):
        with self.assertRaises(ValueError):
            score(self.camera, np.zeros_like(self.camera))

    def test_preview_isolated_from_replay_and_old_calibration(self):
        with patch.dict("os.environ", {"ATHENA_TEA_CALIBRATION": "40j", "ATHENA_TEA_REPLAY_DRIVER": "0.5"}):
            command, env = pilot_command("cinema", "trial", {"PITCH": "0.2"})
        self.assertEqual(command[3], "76..96")
        self.assertEqual(env["ATHENA_TEA_PITCH"], "0.2")
        self.assertEqual(env["ATHENA_TEA_CALIBRATION"], "40k")
        self.assertNotIn("ATHENA_TEA_REPLAY_DRIVER", env)
