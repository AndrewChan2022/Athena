"""Validation failures must be detected before publishing a review edition."""
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from production import cinematic
from validation import tabletop_review
from validation import lighting_review
from validation import set_review
from production.cinematic import COUNT, TOTAL, SHOTS, check_probe, inventory
from validation.cinematic_review import appearance, legal_to_full, frames


def metadata():
    video = dict(codec_type="video", codec_name="h264", width=1920, height=1080,
                 avg_frame_rate="24/1", duration="28.0", color_range="pc",
                 color_space="bt709", pix_fmt="yuvj420p", time_base="1/12288")
    timestamps = [
        dict(media_type="video", best_effort_timestamp=512 * i, key_frame=i % COUNT == 0)
        for i in range(TOTAL)
    ]
    chapters = [
        dict(time_base="1/1000", start=i * 4000, end=(i + 1) * 4000, tags=dict(title=shot.title))
        for i, shot in enumerate(SHOTS)
    ]
    return dict(streams=[video, dict(codec_type="data")], frames=timestamps, chapters=chapters)


class TimingTests(unittest.TestCase):
    def test_morning_fades_reach_black_only_at_the_outer_endpoints(self):
        for name in ("impact", "dawn"):
            gains = [set_review.fade_gain(name, i) for i in range(COUNT)]
            self.assertEqual(gains.count(0.), 1)
            self.assertEqual(gains, sorted(gains, reverse=name == "dawn"))
        self.assertEqual(set_review.fade_gain("impact", 5), 0.5)
        self.assertEqual(set_review.fade_gain("dawn", 80), 1.)
        self.assertEqual(set_review.fade_gain("candle", 95), 1.)

    def test_set_review_dimensions_and_order(self):
        info = metadata()
        info["streams"][0].update(width=960, height=540, color_range="tv", pix_fmt="yuv420p")
        check_probe(info, TOTAL, chapters=True, full=False, size=set_review.PREVIEW)
        with self.assertRaisesRegex(ValueError, "1080p"):
            check_probe(info, TOTAL, chapters=True, full=False)
        self.assertEqual([s.name for s in set_review.NEW], ["impact", "hammer", "pencils", "dawn"])

    def test_all_chapters_in_order(self):
        stream = check_probe(metadata(), TOTAL, chapters=True)
        self.assertEqual(stream["color_space"], "bt709")
        self.assertEqual(list(cinematic.PLAN), [shot.name for shot in SHOTS])
        self.assertEqual(cinematic.chapter_metadata().count("[CHAPTER]"), 7)

    def test_wrong_color_range_wrong_width_or_audio_fails(self):
        for field, value in (("color_range", "tv"), ("width", 1280), ("color_space", "bt601"),
                             ("avg_frame_rate", "24000/1001"), ("duration", "27.999")):
            info = metadata()
            info["streams"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_probe(info, TOTAL)
        info = metadata()
        info["streams"].append(dict(codec_type="audio"))
        with self.assertRaisesRegex(ValueError, "silent"):
            check_probe(info, TOTAL)

    def test_shifted_timestamp_even_when_count_and_fps_are_right(self):
        info = metadata()
        info["frames"][177]["best_effort_timestamp"] += 1
        with self.assertRaisesRegex(ValueError, "177"):
            check_probe(info, TOTAL)

    def test_missing_keyframe_on_a_cut(self):
        info = metadata()
        info["frames"][480]["key_frame"] = 0
        with self.assertRaisesRegex(ValueError, "480"):
            check_probe(info, TOTAL, chapters=True)

    def test_wrong_chapter_title_or_time(self):
        for field, value in (("tags", dict(title="Dawn")), ("end", 7999)):
            info = metadata()
            info["chapters"][1][field] = value
            with self.assertRaisesRegex(ValueError, "hammer"):
                check_probe(info, TOTAL, chapters=True)

    def test_truncated_video(self):
        info = metadata()
        info["frames"].pop()
        with self.assertRaisesRegex(ValueError, "frame count"):
            check_probe(info, TOTAL)


class ProductionTests(unittest.TestCase):
    def test_extra_or_wrong_size_render_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            with self.assertRaisesRegex(ValueError, "Missing"):
                inventory(folder, "dawn")
            for i in range(COUNT):
                Image.new("RGB", (16, 9)).save(folder / f"dawn-{i:03}.png")
            with self.assertRaisesRegex(ValueError, "format"):
                inventory(folder, "dawn")

    def test_existing_delivery_is_untouched(self):
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / cinematic.MOVIE
            target.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                cinematic.build(Namespace(output=Path(root)))
            self.assertEqual(target.read_bytes(), b"existing")

    def test_wrong_locked_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / cinematic.ARCHIVE
            path.parent.mkdir()
            path.write_bytes(b"unrelated")
            with self.assertRaisesRegex(ValueError, "Changed reference"):
                cinematic.check_locked(Namespace(assets=Path(root)))

    def test_full_range_chapter_cannot_be_reencoded(self):
        with self.assertRaisesRegex(ValueError, "copied"):
            cinematic.encode(None, "candle", None)

    def test_render_trace_requires_advanced_geometry_and_correct_samples(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "hammer.log"
            rows = []
            for i in range(COUNT):
                triangles = 10822 if i < 33 else 82786
                rows.append(f"hammer-{i:03}.png | 128 spp | 4 times | triangles: {triangles}")
            text = "\n".join(rows)
            path.write_text(text, encoding="utf8")
            self.assertEqual(cinematic.render_stats(path, "hammer")["triangles"][33], 82786)
            path.write_text(text.replace("128 spp", "32 spp"), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "sampling"):
                cinematic.render_stats(path, "hammer")
            path.write_text(text.replace("82786", "10822"), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "breakup"):
                cinematic.render_stats(path, "hammer")

    def test_changed_component_digest_rejected(self):
        record = dict(spec=dict(edition="38A"), sources=[], frames=["0" * 32] * TOTAL)
        for name, (kind, start) in cinematic.PLAN.items():
            record["sources"].append(dict(shot=name, source=kind, start=start, count=COUNT,
                                          sha256=cinematic.LOCKED.get(kind), png=["a"] * COUNT,
                                          clip=cinematic.LOCKED.get(kind), stats=dict(triangles=[76868] * COUNT),
                                          decoded=cinematic.identity(record["frames"][:COUNT])))
        with patch.object(cinematic, "check_package", return_value=record), patch.object(cinematic, "probe"):
            cinematic.verify_edit(None, None)
            record["frames"][COUNT] = "1" * 32
            with self.assertRaisesRegex(ValueError, "hammer"):
                cinematic.verify_edit(None, None)


class ReferenceTests(unittest.TestCase):
    def test_limited_black_and_white_map_to_full_range(self):
        lookup = legal_to_full()
        np.testing.assert_allclose(lookup[[0, 16, 235, 255]], [0, 0, 255, 255], atol=1e-4)
        self.assertTrue(np.all(np.diff(lookup[16:236]) > 0.))

    def test_exposure_on_calibrated_patches(self):
        image = np.array([[[[0, 0, 0], [255, 255, 255]]]], np.uint8)
        stats = appearance(image)
        self.assertAlmostEqual(stats["median"], 127.5, places=3)
        self.assertEqual(stats["shadow_percent"], 50.)
        self.assertEqual(stats["highlight_percent"], 50.)

    def test_whole_edit_uses_one_frame_range(self):
        with patch("validation.cinematic_review.ffmpeg", return_value=bytes(3 * TOTAL)) as decode:
            selected = frames(None, None, list(range(TOTAL)), 1, 1)
        self.assertEqual(selected.shape, (TOTAL, 1, 1, 3))
        self.assertIn(f"between(n,0,{TOTAL - 1})", str(decode.call_args))

    def test_repeated_reference_index_fails(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            frames(None, None, [2, 2], 2, 2)


class TabletopTests(unittest.TestCase):
    def test_review_rejects_duplicate_missing_and_wrong_format(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = root / "hammer-026.png"
            second = root / "hammer-033.png"
            size = (16, 9)
            inputs = (root, "hammer", (26, 33), size)
            Image.new("RGB", size, "white").save(first)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                tabletop_review.inventory(*inputs)
            second.write_bytes(first.read_bytes())
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                tabletop_review.inventory(*inputs)
            Image.new("RGB", (8, 8), "red").save(second)
            with self.assertRaisesRegex(ValueError, "format"):
                tabletop_review.inventory(*inputs)
            Image.new("RGB", size, "red").save(second)
            self.assertEqual(list(tabletop_review.inventory(*inputs)), [first.name, second.name])

    def test_control_has_equal_pupil_and_frame_indices(self):
        args = Namespace(work=Path("work"), cinema=Path("cinema"), materials=Path("studio"),
                         fracture=True, channels="beauty", width=1920)
        with patch.object(tabletop_review, "configuration") as config, patch("validation.tabletop_review.subprocess.run") as run:
            config.return_value = dict(environment={}, stops={"hammer": 3.2, "pencils": 4.0})
            tabletop_review.render(args)
        calls = [call for call in run.call_args_list if call.args[0][1] == "path"]
        self.assertEqual(len(calls), 14)
        for i in (0, 7):
            for j in range(i, i + 3):
                control = calls[j].args[0]
                kitchen = calls[j + 3].args[0]
                self.assertEqual(control[2:6], kitchen[2:6])
                self.assertAlmostEqual(float(control[8]), float(kitchen[8]) * 0.05)
                self.assertEqual(calls[j].kwargs["env"]["PRISM_RIG"], "window")
                self.assertEqual(calls[j + 3].kwargs["env"]["PRISM_RIG"], "tabletop")


class LightingTests(unittest.TestCase):
    def test_render_uses_twilight_for_dawn_and_preserves_tabletop_controls(self):
        args = Namespace(work=Path("work"), cinema=Path(__file__))
        with patch("validation.lighting_review.subprocess.run") as runner:
            lighting_review.render(args)
        calls = [call for call in runner.call_args_list if call.args[0][1] != "bake"]
        self.assertEqual(len(calls), 12)
        for index, shot in enumerate(lighting_review.SHOOT):
            group = calls[index * 4:index * 4 + 4]
            self.assertEqual([call.args[0][3] for call in group],
                             [str(i) for i in lighting_review.SAMPLES[shot.name]] + ["all"])
            for call in group:
                command = call.args[0]
                env = call.kwargs["env"]
                self.assertEqual(env["PRISM_RIG"], shot.rig)
                self.assertEqual(env["PRISM_GRADE"], shot.grade)
                self.assertEqual(env["PRISM_SHUTTER_TIMES"], "4")
                self.assertEqual(command[4:6], ["960", "64"] if command[3] == "all" else ["1920", "256"])
                if shot.name == "dawn":
                    self.assertEqual(command[1:3], ["study", "dawn"])
                    self.assertEqual(command[7:], ["halton-patch", "180", "4.0", "auto", "cpu"])
                    self.assertEqual(env["PRISM_FRACTURE"], "advanced")
                else:
                    self.assertEqual(command[1], "path")

    def test_changed_comparison_frame_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new("RGB", (16, 9), "red").save(root / "test.png")
            with self.assertRaisesRegex(ValueError, "Changed source"):
                lighting_review.read_pngs(root, {"test.png": "0" * 64})
