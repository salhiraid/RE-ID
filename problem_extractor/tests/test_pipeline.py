"""Crop export (checked with the kit loader), dry run, missing files, refusal rules, and the CLI."""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from problem_extractor.inputs import load_config
from problem_extractor.pipeline import check_out_dir, run

from . import helpers as H

KIT = H.REPO / "reid_eval_kit"


def _load_kit_loader():
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))
    from reid_data import load_dataset  # noqa: E402
    return load_dataset


class CropExportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="probex_crops_"))
        cls.paths = H.make_fixture(cls.tmp / "fx")
        cls.out = cls.tmp / "out"
        cls.cfg_path = H.write_config(cls.tmp / "cfg.yaml", cls.paths, cls.out)
        cls.summary = run(load_config(cls.cfg_path), cls.cfg_path)
        cls.meta = json.loads((cls.out / "problem_set" / "videos" / H.VID / "meta.json").read_text())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_crop_counts_and_rejections(self):
        self.assertEqual(self.meta["n_crops"], 40)
        self.assertEqual(sum(len(t["crops"]) for t in self.meta["tracks"]), 40)
        reasons = sorted(r["reason"] for r in self.meta["rejected_crops"])
        self.assertEqual(reasons, ["cut_by_edge"] * 5 + ["too_small"] * 5)
        self.assertEqual([t["track_id"] for t in self.meta["tracks"]], ["7", "8", "11", "12", "13"])

    def test_identity_is_gt_or_null(self):
        ids = {t["track_id"]: (t["tracklet_id"], t["identity_id"]) for t in self.meta["tracks"]}
        self.assertEqual(ids["7"], ("101_7", "1"))
        self.assertEqual(ids["8"], ("101_8", "2"))
        self.assertEqual(ids["11"], ("101_11", None))   # two GT ids {5,6}
        self.assertEqual(ids["12"], ("101_12", None))   # no association
        notes = {n["track_id"]: n["reason"] for n in self.meta["identity_notes"]}
        self.assertEqual(sorted(notes), ["11", "12", "13"])

    def test_shared_crop_lists_both_problems_and_roles(self):
        t7 = next(t for t in self.meta["tracks"] if t["track_id"] == "7")
        by_frame = {c["frame"]: c for c in t7["crops"]}
        self.assertEqual(sorted(by_frame[10]["problem_ids"]), ["101_swap_1", "101_switch_1"])
        self.assertEqual(by_frame[10]["role"], "event")
        self.assertEqual(by_frame[10]["frame_offset_to_event"], 0)
        self.assertEqual(by_frame[8]["role"], "window")
        self.assertEqual(by_frame[8]["frame_offset_to_event"], -2)
        self.assertEqual(by_frame[20]["problem_ids"], ["101_switch_2"])
        self.assertEqual(by_frame[20]["role"], "event")
        self.assertEqual(by_frame[20]["crop_transform"], {"pad_x": 19, "pad_y": 0})

    def test_crop_pixels_come_from_the_event_frame(self):
        t7 = next(t for t in self.meta["tracks"] if t["track_id"] == "7")
        crop_by_frame = {c["frame"]: c for c in t7["crops"]}
        base = self.out / "problem_set" / "videos" / H.VID
        for f in (8, 10, 12):
            img = cv2.imread(str(base / crop_by_frame[f]["crop_file"]))
            self.assertEqual(img.shape, (224, 224, 3))
            centre = img[102:122, 102:122].mean()
            self.assertAlmostEqual(centre, 4 * f, delta=8, msg=f"frame {f}")

    def test_kit_loader_reads_the_folder(self):
        load_dataset = _load_kit_loader()
        recs = load_dataset(self.out / "problem_set", verbose=False)
        self.assertEqual(len(recs), self.meta["n_crops"])
        by_track = {r.tracklet_id: r.identity_id for r in recs}
        self.assertEqual(by_track["101_7"], "1")
        self.assertEqual(by_track["101_11"], "101_11")  # loader falls back to tracklet_id when identity is null
        expected = {(f"101_{t['track_id']}", c["frame"]): c["crop_transform"]["pad_x"]
                    for t in self.meta["tracks"] for c in t["crops"]}
        self.assertEqual({(r.tracklet_id, r.frame): r.pad_x for r in recs}, expected)


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="probex_pipe_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.paths = H.make_fixture(self.tmp / "fx")

    def test_dry_run_writes_problems_only(self):
        out = self.tmp / "out"
        cfg = H.write_config(self.tmp / "cfg.yaml", self.paths, out)
        s = run(load_config(cfg, dry_run=True), cfg)
        self.assertEqual(s["n_problems"], 11)
        self.assertTrue((out / "problems" / H.VID / "problems.json").is_file())
        self.assertFalse((out / "problem_set").exists())
        with open(out / "problems" / "problem_summary.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 11)
        self.assertEqual(rows[0]["problem_id"], "101_swap_1")
        self.assertEqual(json.loads((out / "problems" / "summary.json").read_text())["by_type"]["switch"], 5)

    def test_missing_files_tolerated_and_logged(self):
        # second csv row: no tracking file, no eval files, no video
        csv_path = self.paths["csv"]
        csv_path.write_text(csv_path.read_text() + "202,videos/202.mp4\n", encoding="utf-8")
        out = self.tmp / "out"
        cfg = H.write_config(self.tmp / "cfg.yaml", self.paths, out)
        s = run(load_config(cfg), cfg)
        empty = s["videos"]["202"]
        self.assertEqual(empty["n_problems"], 0)
        self.assertEqual(sorted(empty["missing_eval_files"]), ["list_associations", "significant_switchs", "swaps", "track", "tracking"])
        self.assertTrue(empty["errors"])  # video file missing: no crops, error recorded
        self.assertEqual(json.loads((out / "problems" / "202" / "problems.json").read_text()), [])
        self.assertTrue((out / "problem_set" / "videos" / H.VID / "meta.json").is_file())
        self.assertFalse((out / "problem_set" / "videos" / "202").exists())

    def test_refuses_output_inside_repo(self):
        with self.assertRaises(SystemExit):
            check_out_dir(H.REPO / "problem_extractor_out_check")

    def test_refuses_overwrite_without_flag(self):
        out = self.tmp / "out"
        cfg = H.write_config(self.tmp / "cfg.yaml", self.paths, out)
        run(load_config(cfg, dry_run=True), cfg)           # dry run then full run is allowed
        run(load_config(cfg), cfg)
        with self.assertRaises(SystemExit):                # second full run without overwrite is refused
            run(load_config(cfg), cfg)
        run(load_config(cfg, dry_run=True), cfg)           # problems.json may always be regenerated

    def test_cli_dry_run(self):
        out = self.tmp / "out_cli"
        cfg = H.write_config(self.tmp / "cfg.yaml", self.paths, out)
        r = subprocess.run([sys.executable, "-m", "problem_extractor", "--config", str(cfg), "--dry_run"],
                           cwd=str(H.REPO), capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("dry_run=True videos=1 problems=11", r.stdout)


if __name__ == "__main__":
    unittest.main()
