"""Run with FFMPEG pointing to a build with libx264 and the testsrc2 source."""
from dataclasses import replace
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from production.masters import configuration, develop, identity, master_root, open_sequence
from production.morning import SHOTS, chapter, cinematic_lighting, morning_set, tabletop_shots
from production.jobs import BINARY, digest, environment
from validation.verification import ffmpeg, inspect, seal, validate, verify


FFMPEG = shutil.which(os.environ.get("FFMPEG", "ffmpeg"))


class SettingsTest(unittest.TestCase):
    def test_morning_set_keeps_old_masters_and_only_dresses_selected_shots(self):
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(width=160, cinema=Path(__file__), channels="beauty",
                                   output=Path(temp), reserve_mib=0)
            selected = morning_set(SHOTS, {"hammer": 2})
            lighting = cinematic_lighting(SHOTS, {})
            changed = []
            for base, previous, shot in zip(SHOTS, lighting, selected, strict=True):
                job = configuration(args, shot)
                if not shot.morning_set:
                    self.assertEqual(job, configuration(args, base))
                    continue
                changed.append(shot.name)
                self.assertNotEqual(identity(configuration(args, previous)), identity(job))
                self.assertEqual(job["environment"]["PRISM_SET"], "morning")
                self.assertEqual(len(job["assets"]["PRISM_MATERIALS"]), 13)
                master_root(args, job).mkdir(parents=True)
                instance = open_sequence(args, job, resume=True)
                self.assertTrue(Path(instance.job["environment"]["PRISM_MATERIALS"]).is_dir())
            self.assertEqual(changed, ["impact", "pencils", "dawn"])
            self.assertEqual(configuration(args, selected[0])["stops"], {"impact": 5.6})
            with self.assertRaisesRegex(ValueError, "unpinned"):
                morning_set([SHOTS[4]], {})

    def test_cinematic_lighting_keeps_the_other_chapters(self):
        args = SimpleNamespace(width=160, cinema=Path(__file__), channels="beauty")
        selected = cinematic_lighting(SHOTS, {})
        changes = []
        for old, new in zip(SHOTS, selected, strict=True):
            job = configuration(args, new)
            if old != new:
                changes.append((new.name, new.rig, new.grade, job["stops"][new.name]))
                self.assertEqual(job["environment"]["PRISM_GRADE"], "off")
                self.assertEqual(job["environment"].get("PRISM_FRACTURE"),
                                 None if new.name == "pencils" else "advanced")
            else:
                self.assertEqual(configuration(args, old), job)
        self.assertEqual(changes, [("hammer", "tabletop", "hammer-daylight", 3.2),
                                   ("pencils", "tabletop", "pencil-daylight", 4.0),
                                   ("dawn", "twilight", "twilight", 4.0)])
        self.assertEqual(cinematic_lighting(SHOTS, {"dawn": 1})[-1], SHOTS[-1])
        with self.assertRaisesRegex(ValueError, "unpinned"):
            cinematic_lighting([SHOTS[4]], {})

    def test_tabletop_only_changes_unpinned_table_chapters(self):
        args = SimpleNamespace(width=160, cinema=Path(__file__), channels="beauty", fracture=True)
        shots = tabletop_shots(SHOTS, {})
        for original, shot in zip(SHOTS, shots, strict=True):
            baseline = configuration(args, original)
            job = configuration(args, shot)
            if shot.name in ("hammer", "pencils"):
                self.assertNotEqual(identity(job), identity(baseline))
                self.assertEqual(job["environment"]["PRISM_RIG"], "tabletop")
                self.assertEqual(job["stops"][shot.name], 3.2 if shot.name == "hammer" else 4.0)
                self.assertEqual(job["solver"], "cache")
            else:
                self.assertEqual(job, baseline)
        self.assertEqual(configuration(args, shots[1])["environment"]["PRISM_FRACTURE"], "advanced")
        pinned = tabletop_shots(SHOTS, {"hammer": 1})
        self.assertEqual(pinned[1], SHOTS[1])
        self.assertEqual(pinned[2], shots[2])
        with self.assertRaisesRegex(ValueError, "unpinned"):
            tabletop_shots(SHOTS, {"hammer": 1, "pencils": 2})
        with self.assertRaisesRegex(ValueError, "unpinned"):
            tabletop_shots([SHOTS[4]], {})

    def test_fracture_invalidates_only_the_two_fracture_masters(self):
        args = SimpleNamespace(width=160, cinema=Path(__file__), hdr=Path(__file__), channels="beauty")
        changed = []
        for shot in SHOTS:
            args.fracture = False
            original = configuration(args, shot)
            args.fracture = True
            advanced = configuration(args, shot)
            if identity(original) != identity(advanced):
                changed.append(shot.name)
                self.assertEqual(advanced["environment"]["PRISM_FRACTURE"], "advanced")
        self.assertEqual(changed, ["hammer", "dawn"])

    def test_material_pack_controls_master_reuse(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            maps = root / "maps"
            shutil.copytree(Path(__file__).resolve().parents[1] / "assets/studio", maps)
            args = SimpleNamespace(width=160, cinema=Path(__file__), channels="beauty", materials=maps,
                                   output=root, reserve_mib=0)
            first = configuration(args, SHOTS[1])
            self.assertEqual(len(first["assets"]["PRISM_MATERIALS"]), 13)
            self.assertEqual(configuration(args, SHOTS[5])["mode"], "halton")
            self.assertEqual(first["mode"], SHOTS[1].filter)
            master_root(args, first).mkdir(parents=True)
            opened = open_sequence(args, first, resume=True)
            self.assertEqual(opened.job["environment"]["PRISM_MATERIALS"], str(maps.resolve()))
            self.assertNotIn("PRISM_MATERIALS", configuration(args, SHOTS[4])["assets"])
            (maps / "metal-height.png").write_bytes(b"replacement")
            self.assertNotEqual(identity(configuration(args, SHOTS[1])), identity(first))
            with self.assertRaisesRegex(ValueError, "Material maps changed"):
                open_sequence(args, first, resume=True)
            (maps / "metal-height.png").unlink()
            with self.assertRaisesRegex(ValueError, "metal-height"):
                configuration(args, SHOTS[1])

    def test_environment_and_master_identity(self):
        with patch.dict(os.environ, PRISM_HDR="missing", PRISM_GRADE="invalid", prism_rig="invalid"):
            self.assertFalse(any(k.upper().startswith("PRISM_") for k in environment()))
        with tempfile.TemporaryDirectory() as folder:
            hdr = Path(folder) / "studio.hdr"
            hdr.write_bytes(b"one")
            args = SimpleNamespace(width=160, cinema=Path(__file__), hdr=hdr, channels="beauty")
            jobs = [configuration(args, shot) for shot in SHOTS]
            self.assertEqual([j["solver"] for j in jobs],
                             ["cpu", "cache", "cache", "flip", "soap", "combustion", "cpu"])
            self.assertEqual(jobs[3]["fps"], 48)
            self.assertEqual(jobs[3]["environment"]["PRISM_CAPILLARY"], "adaptive")
            args.satellites = True
            self.assertNotEqual(identity(configuration(args, SHOTS[3])), identity(jobs[3]))
            self.assertEqual(configuration(args, SHOTS[3])["environment"]["PRISM_CAPILLARY"], "satellites")
            self.assertEqual(configuration(args, SHOTS[4]), jobs[4])
            args.satellites = False
            args.oak_studio = True
            oak = configuration(args, SHOTS[3])
            self.assertEqual(oak["stops"]["splash"], 6.3)
            self.assertEqual(oak["environment"]["PRISM_OAK_STUDIO"], "side-lit")
            self.assertEqual(oak["environment"]["PRISM_CAPILLARY"], "adaptive")
            self.assertNotEqual(identity(oak), identity(jobs[3]))
            self.assertEqual(configuration(args, SHOTS[4]), jobs[4])
            args.swept_return = True
            swept = configuration(args, SHOTS[3])
            self.assertEqual(swept["environment"]["PRISM_CAPILLARY"], "swept")
            self.assertNotEqual(identity(swept), identity(oak))
            self.assertEqual(configuration(args, SHOTS[4]), jobs[4])
            args.swept_return = False
            args.fine_sheet = True
            sheet = configuration(args, SHOTS[3])
            self.assertEqual(sheet["environment"]["PRISM_CAPILLARY"], "sheet")
            self.assertNotEqual(identity(sheet), identity(swept))
            self.assertEqual(configuration(args, SHOTS[4]), jobs[4])
            args.fine_sheet = False
            args.cavity_closure = True
            closure = configuration(args, SHOTS[3])
            self.assertEqual(closure["environment"]["PRISM_CAPILLARY"], "closure")
            self.assertNotEqual(identity(closure), identity(sheet))
            self.assertEqual(configuration(args, SHOTS[4]), jobs[4])
            args.cavity_closure = False
            args.rim_feed = True
            rim = configuration(args, SHOTS[3])
            self.assertEqual(rim["environment"]["PRISM_CAPILLARY"], "rim")
            self.assertNotEqual(identity(rim), identity(closure))
            self.assertEqual(configuration(args, SHOTS[4]), jobs[4])
            args.rim_feed = False
            args.continuous_sheet = True
            continuous = configuration(args, SHOTS[3])
            self.assertEqual(continuous["environment"]["PRISM_CAPILLARY"], "continuous")
            self.assertNotEqual(identity(continuous), identity(rim))
            self.assertEqual(configuration(args, SHOTS[4]), jobs[4])
            args.continuous_sheet = False
            args.calibrated_spray = True
            calibrated = configuration(args, SHOTS[3])
            self.assertEqual(calibrated["environment"]["PRISM_CAPILLARY"], "calibrated")
            self.assertNotEqual(identity(calibrated), identity(continuous))
            args.calibrated_spray = False
            args.oak_studio = False
            self.assertEqual(configuration(args, replace(SHOTS[4], grade="off")), jobs[4])
            keys = {identity(jobs[4])}
            for study in ("soap-burst", "soap-natural", "soap-contact", "soap-macro", "soap-foam", "soap-merge", "soap-ligament"):
                variant = configuration(args, replace(SHOTS[4], solver=study))
                self.assertNotIn(identity(variant), keys)
                self.assertEqual(variant["assets"], jobs[4]["assets"])
                keys.add(identity(variant))
            self.assertEqual(jobs[4]["assets"], {})
            self.assertEqual(jobs[4]["mode"], "interior")
            self.assertEqual(jobs[4]["stops"]["bubbles"], 10.0)
            wide = configuration(args, replace(SHOTS[4], rig="kitchen-wide"))
            self.assertNotIn(identity(wide), keys)
            self.assertEqual(wide["stops"]["bubbles"], 16.0)
            window = configuration(args, replace(SHOTS[4], rig="kitchen-window"))
            self.assertNotEqual(identity(window), identity(wide))
            self.assertEqual(window["assets"], {})
            self.assertEqual(window["stops"]["bubbles"], 16.0)
            original = replace(SHOTS[4], rig="scrim", filter="interference")
            scrim = configuration(args, original)
            self.assertNotIn(identity(scrim), keys)
            hdr.write_bytes(b"two")
            self.assertEqual(configuration(args, SHOTS[4]), jobs[4])
            self.assertNotEqual(configuration(args, original), scrim)
            self.assertEqual(configuration(args, SHOTS[0]), jobs[0])


@unittest.skipUnless(FFMPEG, "set FFMPEG to an FFmpeg executable")
class VerificationTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.args = SimpleNamespace(output=self.root, width=160, keep={"impact": 1}, ffmpeg=FFMPEG)
        self.movie = self.root / "impact/1/clip.mp4"
        self.movie.parent.mkdir(parents=True)
        self.make(self.movie, "null")
        self.job = dict(shot="impact", width=160, fps=24)
        self.spec = dict(job=self.job, master=identity(self.job), edition=1)
        self.hashes = self.movie.with_suffix(".framemd5")

    def make(self, path, vf):
        ffmpeg(self.args, "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=24:duration=4",
               "-vf", vf, "-c:v", "libx264", "-g", "1", "-qp", "20", "-an", path)

    def test_legacy_substitution_does_not_rewrite_evidence(self):
        data, _ = inspect(self.args, self.movie, 96)
        self.hashes.write_bytes(data)
        self.movie.with_name("verified.txt").write_text(repr((SHOTS[0], 160, ["archive"])))
        self.assertEqual(chapter(self.args, SHOTS[0]), self.movie)
        stamp = self.hashes.stat().st_mtime_ns
        wrong = self.root / "hammer.mp4"
        self.make(wrong, "hflip")
        wrong.replace(self.movie)
        with self.assertRaisesRegex(ValueError, "differ"):
            chapter(self.args, SHOTS[0])
        self.assertEqual(self.hashes.read_bytes(), data)
        self.assertEqual(self.hashes.stat().st_mtime_ns, stamp)

    def test_kitchen_default_keeps_legacy_panorama_readable(self):
        data, hashes = inspect(self.args, self.movie, 96)
        self.hashes.write_bytes(data)
        original = replace(SHOTS[4], rig="panorama", filter="interference")
        stamp = self.movie.with_name("verified.txt")
        descriptor = repr((original, 160, ["archive"]))
        stamp.write_text(descriptor)
        self.assertEqual(validate(self.args, self.movie, SHOTS[4], 1), hashes)
        self.assertEqual(stamp.read_text(), descriptor)

    def test_one_changed_frame_and_reordered_edit(self):
        original, expected = inspect(self.args, self.movie, 96)
        self.hashes.write_bytes(original)
        changed = self.root / "changed.mp4"
        self.make(changed, "negate=enable=eq(n\\,42)")
        _, frames = inspect(self.args, changed, 96)
        self.assertEqual([i for i in range(96) if frames[i] != expected[i]], [42])
        changed.replace(self.movie)
        with self.assertRaisesRegex(ValueError, "differ"):
            verify(self.args, self.movie, 96)
        self.assertEqual(self.hashes.read_bytes(), original)
        with self.assertRaisesRegex(ValueError, "ordered chapter"):
            seal(self.args, self.movie, {}, [], frames[::-1])
        self.assertEqual(self.hashes.read_bytes(), original)

    def test_edition_binding_and_corruption(self):
        seal(self.args, self.movie, self.spec, [{}] * 96)
        baseline = self.hashes.read_bytes()
        validate(self.args, self.movie, SHOTS[0], 1)
        with self.assertRaisesRegex(ValueError, "Wrong shot"):
            validate(self.args, self.movie, SHOTS[1], 1)
        with self.assertRaisesRegex(ValueError, "Wrong shot"):
            validate(self.args, self.movie, SHOTS[0], 2)
        with self.movie.open("r+b") as stream:
            stream.seek(1024)
            stream.write(b"broken")
        with self.assertRaisesRegex(ValueError, "Changed chapter"):
            validate(self.args, self.movie, SHOTS[0], 1)
        self.assertEqual(self.hashes.read_bytes(), baseline)


@unittest.skipUnless(BINARY.is_file(), "requires native Cinema RT")
class MasterTest(unittest.TestCase):
    def test_repair_regrade_and_reject_altered_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = SimpleNamespace(output=root, cinema=BINARY, channels="beauty", width=160, reserve_mib=64)
            shot = replace(SHOTS[0], spp=4, times=2)
            job = configuration(args, shot)
            frames = master_root(args, job) / "frames"
            original = frames / "impact-020.exr"
            damaged = frames / "impact-037.exr"
            for name in ("first", "second", "third", "bad"):
                (root / name).mkdir()
            with patch.dict(os.environ, PRISM_HDR="absent", PRISM_EXR_SPACE="acescg", PRISM_GRADE="broken"):
                rows = develop(args, job, root / "first", "off")
            stamp = original.stat().st_mtime_ns
            damaged.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "damaged source"):
                develop(args, job, root / "bad", "off", rows)
            self.assertEqual(damaged.read_bytes(), b"broken")
            self.assertEqual(develop(args, job, root / "second", "off"), rows)
            self.assertEqual(original.stat().st_mtime_ns, stamp)
            before = {p.name: p.stat().st_mtime_ns for p in frames.glob("*.exr")}
            with patch("production.jobs.Sequence.render", side_effect=AssertionError("re-simulated")):
                self.assertEqual(develop(args, job, root / "third", "ember"), rows)
            self.assertEqual(before, {p.name: p.stat().st_mtime_ns for p in frames.glob("*.exr")})
            preview = "frames/impact-020.png"
            self.assertNotEqual(digest(root / "first" / preview), digest(root / "third" / preview))


if __name__ == "__main__":
    unittest.main()
