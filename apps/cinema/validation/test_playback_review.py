from types import SimpleNamespace
import unittest

import numpy as np

from production import foam_playback
from production.candle_rounding import Exposure, stabilize_detail
from production.cinematic import COUNT, SHOTS, TOTAL
from production.masters import identity
from validation.playback_review import BASELINE, validate_chapters, validate_foam


class ReflectionTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((48, 64))
        light = (40 + 160 * (x < y)).astype(np.float32)
        chroma = np.full((24, 32), 128., np.float32)
        self.center = [light, chroma, chroma]
        self.taper = np.ones_like(light)

    def test_hold_and_occlusion_cannot_add_contrast(self):
        hidden = [np.full_like(plane, 247.) for plane in self.center]
        for neighbor, weight in ((self.center, self.taper), (hidden, self.taper * 0.)):
            actual = foam_playback.resolve(self.center, [(neighbor, weight)], self.taper)
            for old, new in zip(self.center, actual, strict=True):
                np.testing.assert_array_equal(old, new)

    def test_inconsistent_flow_and_reflection_changes_are_rejected(self):
        xy = foam_playback.grid((24, 32))
        zero = np.zeros_like(xy)
        for other, reverse in ((self.center, zero + 4.), ([p + 55. for p in self.center], zero)):
            _, support = foam_playback.aligned(self.center, other, zero, reverse, xy)
            self.assertEqual(float(support.max()), 0.)

    def test_flow_carries_a_translation(self):
        xy = foam_playback.grid((24, 32))
        neighbor = [np.roll(p, shift, axis=1) for p, shift in zip(self.center, (4, 2, 2), strict=True)]
        offset = np.zeros_like(xy)
        offset[..., 0] = 2.
        other, support = foam_playback.aligned(self.center, neighbor, offset, -offset, xy)
        np.testing.assert_array_equal(other[0][:, 8:-8], self.center[0][:, 8:-8])
        self.assertTrue(np.all(support[:, 8:-8] > 0.99))

    def test_one_softened_pane_fails(self):
        better = dict(before=1., after=0.9)
        report = dict.fromkeys(("rms", "chromatic_rms", "integer_rms", "fastest_quartile_rms",
                                "worst_transition_rms", "brightness_second_difference_rms"), better)
        report.update(per_pane_rms=[better], per_pane_native_edges=[dict(better, seed=(1, 1))])
        with self.assertRaisesRegex(ValueError, "contrast"):
            validate_foam(report)


class PlaybackTests(unittest.TestCase):
    def test_preserves_held_and_untracked_smoke(self):
        target = np.full((16, 24), 13.3, np.float32)
        frames = [Exposure(target.copy(), np.ones_like(target), np.rint(target).astype(np.uint8))
                  for _ in range(2)]
        frames[0].held = True
        frames[1].links.append(SimpleNamespace(weight=np.empty((0, 0))))
        stabilize_detail(frames)
        for frame in frames:
            np.testing.assert_array_equal(frame.values, 13)
            np.testing.assert_array_equal(frame.target, target)

    def test_drop_an_isolated_rounding_spike_only_on_valid_tracks(self):
        class StaticLink:
            index = 0
            region = np.s_[:, :]
            weight = np.ones((32, 32), np.float32)

            def warp(self, image):
                return image

        link = StaticLink()
        link.weight[:, 16:] = 0.
        target = np.full(link.weight.shape, 15.4, np.float32)
        values = np.rint(target).astype(np.uint8)
        previous = Exposure(target.copy(), np.ones_like(target), values.copy())
        current = Exposure(target.copy(), np.ones_like(target), values.copy())
        current.values[8, 8] = 16
        current.values[8, 16] = 16
        current.links.append(link)
        stabilize_detail([previous, current])
        self.assertEqual(current.values[8, 8], 15)
        self.assertEqual(current.values[8, 16], 16)
        self.assertTrue(np.all(np.abs(current.values - target) <= 1.05))

    def test_retained_chapter_must_match_production(self):
        prior = dict(frames=list(range(TOTAL)))
        record = dict(spec=dict(edition="38E", baseline=BASELINE), frames=prior["frames"].copy(), sources=[])
        for index, shot in enumerate(SHOTS):
            section = slice(index * COUNT, (index + 1) * COUNT)
            if shot.name in ("bubbles", "candle"):
                record["frames"][section.stop - 1] = -index
            record["sources"].append(dict(shot=shot.name, decoded=identity(record["frames"][section]),
                                          control=identity(prior["frames"][section])))
        validate_chapters(record, prior)
        record["frames"][0] = -10
        record["sources"][0]["decoded"] = identity(record["frames"][:COUNT])
        with self.assertRaisesRegex(ValueError, "retained"):
            validate_chapters(record, prior)


if __name__ == "__main__":
    unittest.main()
