"""Event alignment and droplet diagnostics for the wooden splash."""
import unittest

from validation.splash_calibration import chain_centers, flight, prism_index
from production.splash_delivery import paired_indices


class CalibrationTest(unittest.TestCase):
    def test_constant_alignment(self):
        self.assertEqual(prism_index(624), 42)
        self.assertEqual(prism_index(666), 100)
        frames = [prism_index(i) for i in range(622, 708)]
        self.assertEqual(len(set(frames)), 86)
        self.assertEqual(frames[-1], 157)

    def test_pairing_never_weights_a_delivery_frame_twice(self):
        self.assertEqual(paired_indices(range(661, 671)), list(range(46, 54)))

    def test_straight_and_bent_chains(self):
        line = [(x, 0., 0.6, 0.02) for x in (-0.1, 0., 0.1)]
        self.assertEqual(chain_centers(line), 1)
        line[1] = (0., 0.05, 0.6, 0.02)
        self.assertEqual(chain_centers(line), 0)
        line[1] = (0., 0., 0.6, 0.005)
        self.assertEqual(chain_centers(line), 0)

    def test_counts_are_weighted_per_bead_and_include_only_the_window(self):
        rows = ["flight 40 Some((0.03, 4.1))", "flight 330 Some((0.87, -0.6))"]
        for tick in range(110, 261, 10):
            rows.append(f"bead {tick} 0 0 0.6 0.02")
        rows.extend(["bead 170 -0.1 0 0.6 0.02", "bead 170 0.1 0 0.6 0.02"])
        result = flight("\n".join(rows))
        self.assertEqual(result["observations"], 16)
        self.assertEqual(result["center_fraction"], 1 / 16)
        self.assertIsNone(result["first_absent_tick"])
        self.assertIsNone(result["apex"])
        rows.insert(0, "flight 10 None")
        rows.extend(["bulk 174 1.01 0.71 950", "flight 401 None", "flight 410 None", "apex 244 0.82"])
        rows.append("rim 174 42 2830")
        rows.append("fed section ticks 314")
        rows.append("front 225 2 18 [8, 9, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]")
        measured = flight("\n".join(rows), model_units=True)
        self.assertEqual(measured["front"][225]["occupied_sectors"], 2)
        with self.assertRaises(ValueError):
            flight("\n".join(rows).replace("front 225 2", "front 225 4"))
        self.assertEqual(measured["fed_section_ticks"], 314)
        self.assertEqual(measured["rim"][174], {"occupied_sectors": 42, "markers": 2830})
        self.assertEqual(measured["rebound"][40]["z_model"], 0.03)
        self.assertEqual(measured["spray"][0]["top_model"], 0.6)
        self.assertEqual(measured["first_absent_tick"], 401)
        self.assertEqual(measured["apex"], {"tick": 244, "height": 0.82})
        self.assertEqual(measured["bulk"][174]["markers"], 950)
        with self.assertRaises(ValueError):
            flight("\n".join(rows[3:]))
