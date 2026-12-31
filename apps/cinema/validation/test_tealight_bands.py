import unittest

import numpy as np

from tealight_bands import characterize, widths


class BandTests(unittest.TestCase):
    def test_linear_interpolation_at_half_prominence(self):
        signal = np.array([[0.], [8.], [12.], [8.], [0.]])
        measured = widths(signal == 12, signal, signal)
        np.testing.assert_allclose(measured, [2.5])
        self.assertIsNone(characterize(np.zeros((40, 5)), 5)["median_px"])

    def test_folds_separate_but_single_pixel_noise_does_not(self):
        y = np.arange(120)[:, None]
        signal = np.zeros((120, 72))
        signal[11, 30] = 150
        signal += 60 * np.exp(-((y - 40) / 5) ** 2)
        self.assertEqual(characterize(signal, 5)["layered"], 0)
        signal += 30 * np.exp(-((y - 62) / 4) ** 2)
        self.assertEqual(characterize(signal, 5)["layered"], 72)
        self.assertEqual(characterize(signal, 5)["triple"], 0)
