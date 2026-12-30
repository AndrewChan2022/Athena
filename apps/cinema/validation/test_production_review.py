import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

from production import cinematic
from production.masters import configuration, identity
from validation.production_audit import Stability
from validation.production_review import GRADE_EV, PLAN, REVISED, validate_render


def example(name):
    shot = REVISED[name]
    args = Namespace(cinema=Path(__file__), width=1920, channels="beauty")
    job = configuration(args, shot)
    count = cinematic.COUNT
    triangles = [250000] * count
    if name == "hammer":
        triangles[33:] = [322000] * (count - 33)
    stats = dict(times=[8] * count, triangles=triangles)
    return dict(shot=name, job=job, master=identity(job), stats=stats, grade=shot.grade,
                grade_ev=GRADE_EV.get(name), png=list(range(count)), linear=list(range(count)))


class ProductionEditTests(unittest.TestCase):
    def test_retain_only_three_locked_chapters(self):
        self.assertEqual(list(PLAN), list(cinematic.PLAN))
        self.assertEqual(list(REVISED), ["impact", "hammer", "pencils", "dawn"])
        for name in ("splash", "bubbles", "candle"):
            self.assertEqual(PLAN[name], cinematic.PLAN[name])
        for name in REVISED:
            self.assertEqual(PLAN[name], ("render", 0))
            item = example(name)
            validate_render(item)
            self.assertEqual(item["job"]["samples"], 768 if name == "dawn" else 384)

    def test_production_requires_full_sampling_and_native_resolution(self):
        for key, wrong in (("width", 960), ("samples", 256), ("times", 4), ("channels", "none")):
            with self.subTest(key=key):
                item = example("impact")
                item["job"][key] = wrong
                item["master"] = identity(item["job"])
                with self.assertRaisesRegex(ValueError, "master"):
                    validate_render(item)

    def test_grade_is_recorded_separately_from_the_ungraded_master(self):
        item = example("pencils")
        self.assertEqual(item["job"]["environment"]["PRISM_GRADE"], "off")
        self.assertEqual(item["grade_ev"], -0.06)
        item["grade_ev"] = None
        with self.assertRaisesRegex(ValueError, "grade"):
            validate_render(item)

    def test_dropped_shutter_sample_or_missing_fracture(self):
        for key in ("triangles", "times"):
            with self.subTest(key=key):
                item = example("hammer")
                item["stats"][key][33] = 250000 if key == "triangles" else 4
                with self.assertRaises(ValueError):
                    validate_render(item)

    def test_missing_scene_or_duplicate_development(self):
        item = example("dawn")
        del item["job"]["environment"]["PRISM_FRACTURE"]
        item["master"] = identity(item["job"])
        with self.assertRaisesRegex(ValueError, "scene"):
            validate_render(item)
        for key in ("png", "linear"):
            item = example("pencils")
            item[key][3] = item[key][4]
            with self.assertRaisesRegex(ValueError, "repeated"):
                validate_render(item)

    def test_impact_and_dawn_fades_apply_only_to_rendered_inputs(self):
        for name, expected in (("impact", ["fade=in:0:10"]), ("dawn", ["fade=out:80:15"]),
                               ("hammer", []), ("pencils", [])):
            _, filters = cinematic.render_input(Path("."), name)
            self.assertEqual([f for f in filters if f.startswith("fade=")], expected)


class StabilityTests(unittest.TestCase):
    def test_cuts_and_fades_are_excluded(self):
        audit = Stability()
        frame = np.full((8, 8), 100, np.uint8)
        for i in range(12):
            audit.observe("impact", i, frame, frame)
        audit.observe("hammer", 0, frame, frame)
        self.assertEqual([row["frame"] for row in audit.results["impact"]], [11])
        self.assertEqual(audit.results["hammer"], [])

    def test_motion_rejected_and_playback_variation_measured_on_same_pixels(self):
        audit = Stability()
        base = np.full((8, 16), 100, np.uint8)
        later = base.copy()
        later[:, 8:] = 180
        audit.observe("hammer", 0, base, base)
        audit.observe("hammer", 1, later, later - 2)
        row = audit.results["hammer"][0]
        self.assertEqual(row["coverage"], 0.5)
        self.assertEqual(row["source"], 0.)
        self.assertEqual(row["delivery"], 2.)
        self.assertEqual(row["change_error"], 2.)


if __name__ == "__main__":
    unittest.main()
