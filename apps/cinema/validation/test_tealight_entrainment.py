import unittest

import numpy as np

from tealight_entrainment import transfer


def parcel(slot, height, mass, age):
    return [slot, 0, 0, height, age, mass]


class TransferTests(unittest.TestCase):
    def test_crossing_rebirth_and_exit(self):
        before = np.array([
            parcel(1, 0, 5, 0),
            parcel(2, 1, 3, 0),
            parcel(5, 2, 8, 1),
            parcel(6, 2, 7, 1),
        ])
        after = np.array([
            parcel(1, 1, 5, 1 / 24),
            parcel(2, 0, 3, 1 / 24),
            parcel(5, 2, 2, 0),
        ])
        result = transfer(before, after, 1)
        self.assertEqual(result["upward"], 5)
        self.assertEqual(result["downward"], 3)
        self.assertEqual(result["entered"], 2)
        self.assertEqual(result["retired"], 15)
        self.assertEqual(result["inventory"], 7)
        self.assertEqual(result["balance_error"], 0)

    def test_survivor_cannot_gain_mass(self):
        with self.assertRaises(ValueError):
            transfer(np.array([parcel(1, 0, 5, 0)]), np.array([parcel(1, 1, 6, 1 / 24)]), 1)
