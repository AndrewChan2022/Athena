"""Final chapter handoff and integrity checks."""
import copy
import unittest
from argparse import Namespace
from pathlib import Path

from production.final_cut import COUNT, SHOTS, SPLASH, TOTAL, settings, validate_chapters, validate_source
from production.masters import configuration, identity


class FinalCutTests(unittest.TestCase):
    def setUp(self):
        self.before = dict(frames=list(range(TOTAL)))
        self.splash = list(range(TOTAL, TOTAL + COUNT))
        self.after = dict(frames=[], sources=[])
        for index, shot in enumerate(SHOTS):
            start = index * COUNT
            old = self.before["frames"][start:start + COUNT]
            new = self.splash if shot == SPLASH else old
            self.after["frames"].extend(new)
            self.after["sources"].append(dict(shot=shot.name, control=identity(old), decoded=identity(new)))

    def test_exact_replacement(self):
        validate_chapters(self.after, self.before, self.splash)
        with self.assertRaisesRegex(ValueError, "splash frame"):
            validate_chapters(self.after, self.before, self.splash[::-1])

    def test_changed_neighbor_rejected_even_with_updated_hash(self):
        index = SHOTS.index(SPLASH) + 1
        start = index * COUNT
        self.after["frames"][start] = -1
        self.after["sources"][index]["decoded"] = identity(self.after["frames"][start:start + COUNT])
        with self.assertRaisesRegex(ValueError, "retained chapter"):
            validate_chapters(self.after, self.before, self.splash)

    def test_incomplete_or_stale_splash(self):
        index = SHOTS.index(SPLASH)
        start = index * COUNT
        for stale in (self.before["frames"][start], self.splash[1]):
            record = copy.deepcopy(self.after)
            record["frames"][start] = stale
            new = record["frames"][start:start + COUNT]
            record["sources"][index]["decoded"] = identity(new)
            with self.assertRaisesRegex(ValueError, "splash frame"):
                validate_chapters(record, self.before, new)

    def test_requires_calibrated_master(self):
        options = settings(Namespace(work=Path("."), cinema=Path(__file__)))
        job = configuration(options, SPLASH)
        item = dict(job=job, master=identity(job), grade=SPLASH.grade,
                    linear=list(range(COUNT * 2)), developed=list(range(COUNT)))
        validate_source(item)
        item["linear"].pop()
        with self.assertRaisesRegex(ValueError, "linear"):
            validate_source(item)
        job["environment"]["PRISM_CAPILLARY"] = "continuous"
        item["master"] = identity(job)
        with self.assertRaisesRegex(ValueError, "calibrated"):
            validate_source(item)
