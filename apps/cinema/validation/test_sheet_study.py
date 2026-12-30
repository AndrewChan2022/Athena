"""Checks for physical units and ownership in sheet diagnostics."""
import math
import unittest

from validation.sheet_study import diameters, front_spans, read_run, study


class DistributionTest(unittest.TestCase):
    def test_front_spans_include_unfitted_control_and_both_floors(self):
        rows = [f"span {mode} {tick} {floor} (8, 123, 138)"
                for mode in ("Rim", "Unfitted", "Continuous")
                for tick in (174, *range(204, 241, 3)) for floor in (0.06, 0.1)]
        log = "\n".join(rows) + "\ntest result: ok."
        self.assertEqual(front_spans(log)["Unfitted"][225][0.1]["sectors"], 8)
        final_rows = [row.replace("Continuous", "Calibrated") for row in rows if "Rim" not in row]
        final_log = "\n".join(final_rows) + "\ntest result: ok."
        self.assertEqual(front_spans(final_log, calibrated=True)["Calibrated"][225][0.1]["sectors"], 8)
        with self.assertRaises(ValueError):
            front_spans(log, calibrated=True)
        for invalid in (log + "\n" + rows[0], log.replace(rows[-1], ""),
                        log.replace("123", "139"), log.replace("ok.", "FAILED.")):
            with self.assertRaises(ValueError):
                front_spans(invalid)

    def test_number_volume_and_area_weighting(self):
        data = diameters({1: 3, 8: 1}, 0.014)
        single = 0.014 * (6 / math.pi) ** (1 / 3)
        self.assertEqual(data["count"], 4)
        self.assertEqual(data["detached_markers"], 11)
        self.assertAlmostEqual(data["number_median_m"], single)
        self.assertAlmostEqual(data["dv50_m"], 2 * single)
        self.assertAlmostEqual(data["d32_m"], single * 11 / 7)

    def test_same_physical_parcel_at_two_resolutions(self):
        coarse = diameters({1: 10, 3: 5}, 0.02)
        fine = diameters({8: 10, 24: 5}, 0.01)
        for name in ("dv10_m", "dv50_m", "dv90_m", "d32_m"):
            self.assertAlmostEqual(coarse[name], fine[name])

    def test_closure_requires_both_transfers_and_uses_model_lengths(self):
        common = "tests::closure_splash_returns_reserved_markers ... "
        central = round((4 / 3) * math.pi * (0.081 / 0.014) ** 3)
        for method in ("Flip(0.94)", "Apic"):
            common += (
                f"withdrawn 0 returned 0 airborne 0\n{method} 12 height 0.1\n"
                f"withdrawn {central + 1} returned {central + 1} airborne 0\n"
                f"{method} 820 height 0.01 max CFL 0.94 div 0.01\n"
                "separated 1, satellites 1\n"
                "spray diagnostics SprayStats { emitted: 2, merged: 0, landed: 2, lifetime_ticks: 1, "
                "longest_ticks: 1, landing_sizes: {1: 1}, landing_ages: [1, 0, 0, 0, 0] }\n"
            )
        log = common + "test result: ok."
        runs = study(log, closure=True)["results"]["closure"]
        self.assertEqual(runs["Apic"]["spacing_model"], 0.014)
        rim_log = log.replace("closure_splash", "rim_splash")
        self.assertEqual(study(rim_log, rim=True)["results"]["rim"], runs)
        continuous = log.replace("closure_splash", "continuous_splash")
        self.assertEqual(study(continuous, continuous=True)["results"]["continuous"], runs)
        calibrated = log.replace("closure_splash", "calibrated_splash")
        self.assertEqual(study(calibrated, calibrated=True)["results"]["calibrated"], runs)
        with self.assertRaises(ValueError):
            study(rim_log, closure=True)
        self.assertIn("d32_model", runs["Flip(0.94)"]["diameters"])
        with self.assertRaises(ValueError):
            study(log.replace("Apic", "Flip(0.94)"), closure=True)

    def test_rejects_inconsistent_mass_and_invalid_sizes(self):
        for histogram in ({}, {0: 1}, {3: -1}):
            with self.assertRaises(ValueError):
                diameters(histogram, 0.014)
        with self.assertRaises(ValueError):
            read_run("withdrawn 34 returned 17 airborne 0", 0.014)
