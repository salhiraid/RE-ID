"""Crop export (checked with the kit loader), dry run, missing files, refusal rules, config keys, and the CLI."""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2

from problem_extractor.crops import export_video_crops
from problem_extractor.inputs import load_config
from problem_extractor.parsers import parse_associations, parse_tracking
from problem_extractor.pipeline import check_out_dir, run
from problem_extractor.problems import build_problems, number_problems

from . import helpers as H

KIT = H.REPO / "reid_eval_kit"


def _load_kit_loader():
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))
    from reid_data import load_dataset  # noqa: E402
    return load_dataset


class CropExportTest(unittest.TestCase):
    """Fixture (window 2, SWITCH_START): swap_1 on hypo 7 at T=10; switches sorted by T: switch_1 10-->7 (T=0),
    switch_2 7-->8 (T=10), switch_3 7-->11 (T=20), switch_4 9-->12 (T=30), switch_5 12-->13 (T=40).
    One copy per (problem, hypo, frame): 5+(3+5+3+3+5+3)=35 crops; 5 cut by edge (hypo 9, frames 28-32), 3 too small
    (hypo 10, frames 0-2)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="probex_crops_"))
        cls.paths = H.make_fixture(cls.tmp / "fx")
        cls.out = cls.tmp / "out"
        cls.cfg_path = H.write_config(cls.tmp / "cfg.yaml", cls.paths, cls.out)
        cls.summary = run(load_config(cls.cfg_path), cls.cfg_path)
        cls.base = cls.out / "problem_set" / "videos" / H.VID
        cls.meta = json.loads((cls.base / "meta.json").read_text())
        cls.tracks = {t["tracklet_id"]: t for t in cls.meta["tracks"]}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_crop_counts_and_rejections(self):
        self.assertEqual(self.meta["n_crops"], 35)
        self.assertEqual(sum(len(t["crops"]) for t in self.meta["tracks"]), 35)
        reasons = sorted(r["reason"] for r in self.meta["rejected_crops"])
        self.assertEqual(reasons, ["cut_by_edge"] * 5 + ["too_small"] * 3)
        self.assertEqual(sorted(self.tracks), sorted([
            "101_swap_1_7", "101_switch_1_7", "101_switch_2_7", "101_switch_2_8", "101_switch_3_7",
            "101_switch_3_11", "101_switch_4_12", "101_switch_5_12", "101_switch_5_13"]))

    def test_copies_are_per_problem_and_on_disk(self):
        # hypo 7 frame 10 is requested by swap_1 and switch_2: two copies, two files, two tracks
        a = self.base / "crops" / "101_swap_1" / "7" / "10.jpg"
        b = self.base / "crops" / "101_switch_2" / "7" / "10.jpg"
        self.assertTrue(a.is_file() and b.is_file())
        self.assertTrue(a.read_bytes() and b.read_bytes())
        files = [c["crop_file"] for t in self.meta["tracks"] for c in t["crops"]]
        self.assertEqual(len(files), len(set(files)))  # no path is shared between tracks
        for rel in files:
            self.assertTrue((self.base / rel).is_file(), rel)
            self.assertRegex(rel, r"^crops/101_(swap|switch)_\d+/\d+/\d+\.jpg$")
        self.assertEqual(self.tracks["101_swap_1_7"]["crops"][2]["crop_file"], "crops/101_swap_1/7/10.jpg")
        self.assertEqual(self.tracks["101_switch_2_7"]["crops"][2]["crop_file"], "crops/101_switch_2/7/10.jpg")
        for t in self.meta["tracks"]:
            self.assertEqual(t["tracklet_id"], f"{t['problem_id']}_{t['hypo_id']}")

    def test_labels_come_from_the_annotation_iou(self):
        # helpers.annotation_xml: annotation 41 = hypo 7's box, 42 = hypo 8's box on every frame; 11, 12, 13 have none
        ids = {k: (t["identity_id"], t["label_source"]) for k, t in self.tracks.items()}
        self.assertEqual(ids["101_swap_1_7"], ("41", "annotation_iou"))
        self.assertEqual(ids["101_switch_1_7"], ("41", "annotation_iou"))
        self.assertEqual(ids["101_switch_2_7"], ("41", "annotation_iou"))
        self.assertEqual(ids["101_switch_2_8"], ("42", "annotation_iou"))
        self.assertEqual(ids["101_switch_3_11"], (None, "unlabelled"))
        self.assertEqual(ids["101_switch_4_12"], (None, "unlabelled"))
        self.assertEqual(ids["101_switch_5_13"], (None, "unlabelled"))
        self.assertEqual(self.tracks["101_swap_1_7"]["assoc_gt_ids"], [1])          # association kept for reference
        self.assertEqual(self.tracks["101_switch_2_8"]["assoc_gt_ids"], [2])
        self.assertEqual(self.tracks["101_switch_3_11"]["assoc_gt_ids"], [5, 6])
        for t in self.tracks.values():
            for c in t["crops"]:
                self.assertEqual(c["label_source"], "annotation_iou" if c["identity_id"] else "unlabelled")
                if t["kind"] == "history" and t["problem_id"] == "101_swap_1":
                    self.assertEqual(c["identity_id"], t["identity_id"])
        self.assertEqual(sum(self.meta["label_source_counts"].values()), self.meta["n_crops"])
        self.assertEqual(self.meta["identity_notes"], [])
        self.assertEqual(self.meta["source"]["annotation_file"], str(self.paths["root"] / "annotation" / f"{H.VID}.xml"))

    def test_roles_and_offsets_per_problem(self):
        by_frame = {c["frame"]: c for c in self.tracks["101_swap_1_7"]["crops"]}
        self.assertEqual(sorted(by_frame), [8, 9, 10, 11, 12])
        self.assertEqual(by_frame[10]["role"], "event")
        self.assertEqual(by_frame[10]["frame_offset_to_event"], 0)
        self.assertEqual(by_frame[8]["role"], "window")
        self.assertEqual(by_frame[8]["frame_offset_to_event"], -2)
        by_frame = {c["frame"]: c for c in self.tracks["101_switch_2_7"]["crops"]}  # switch T = first frame of h2 = 10
        self.assertEqual(sorted(by_frame), [8, 9, 10, 11, 12])
        self.assertEqual(by_frame[10]["role"], "event")
        self.assertEqual(by_frame[10]["crop_transform"], {"pad_x": 19, "pad_y": 0})

    def test_crop_pixels_come_from_the_event_frame(self):
        crop_by_frame = {c["frame"]: c for c in self.tracks["101_swap_1_7"]["crops"]}
        for f in (8, 10, 12):
            img = cv2.imread(str(self.base / crop_by_frame[f]["crop_file"]))
            self.assertEqual(img.shape, (224, 224, 3))
            centre = img[102:122, 102:122].mean()
            self.assertAlmostEqual(centre, 4 * f, delta=8, msg=f"frame {f}")

    def test_miss_and_precision_problems_have_no_crops(self):
        names = {p.name for p in (self.base / "crops").iterdir()}
        self.assertTrue(all(n.startswith(("101_swap_", "101_switch_")) for n in names), names)
        self.assertEqual(self.summary["by_type"]["miss_cov"], 2)  # still listed in problems.json

    def test_kit_loader_reads_the_folder(self):
        load_dataset = _load_kit_loader()
        recs = load_dataset(self.out / "problem_set", verbose=False)
        self.assertEqual(len(recs), self.meta["n_crops"])
        by_track = {r.tracklet_id: r.identity_id for r in recs}
        self.assertEqual(by_track["101_swap_1_7"], "41")   # annotation id by IoU, not the association
        self.assertEqual(by_track["101_switch_4_12"], "101_switch_4_12")  # loader falls back to tracklet_id when identity is null
        expected = {(t["tracklet_id"], c["frame"]): c["crop_transform"]["pad_x"]
                    for t in self.meta["tracks"] for c in t["crops"]}
        self.assertEqual({(r.tracklet_id, r.frame): r.pad_x for r in recs}, expected)


class NoAnnotationLabelTest(unittest.TestCase):
    """No annotation file: every crop is unlabelled, the association labels are kept per track (assoc_gt_ids)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="probex_amb_"))
        paths = H.make_fixture(cls.tmp / "fx")
        tracking, _ = parse_tracking(H.tracking_text(H.SWITCH_START))
        assoc_text = "({7}, {1,2})\n({8}, {1,2})\n({9}, {3})\n"
        records, _ = build_problems(H.VID, assoc_text, "10: 7-->8\n", "9 7\n10 7\n19 13\n20 13\n", None, tracking)
        problems = number_problems(H.VID, records)
        cls.out = cls.tmp / "out" / "videos" / H.VID
        cls.meta = export_video_crops(H.VID, paths["video"], cls.out, problems, tracking, window=1, crop_size=224,
                                      min_box_px=32, source={}, assoc=parse_associations(assoc_text)[0])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_all_crops_unlabelled_and_association_kept(self):
        self.assertTrue(all(t["identity_id"] is None and t["label_source"] == "unlabelled" for t in self.meta["tracks"]))
        self.assertEqual(self.meta["label_source_counts"], {"unlabelled": 8})  # swap_1 3 + switch_2 (7: 3, 8: 2) + switch_1 (7: 3)
        by_pid = {t["problem_id"]: t for t in self.meta["tracks"] if t["kind"] == "history"}
        self.assertEqual(by_pid["101_swap_1"]["assoc_gt_ids"], [1, 2])   # hypo 7 has two GT ids: kept, not chosen
        self.assertNotIn("101_swap_2", by_pid)  # hypo 13 starts at frame 40: no box in the window of its swap at 20
        self.assertEqual([(n["track_id"], n["reason"], n["dropped"]) for n in self.meta["identity_notes"]],
                         [("101_swap_2_13", "no box in window", True)])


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
        summ = json.loads((out / "problems" / "summary.json").read_text())
        self.assertEqual(summ["by_type"]["switch"], 5)
        self.assertEqual((summ["problems_version"], summ["swap_problems_unpaired"]), (2, 0))
        self.assertEqual((rows[0]["frame"], rows[0]["last_old_frame"]), ("10", "9"))
        sw = next(p for p in json.loads((out / "problems" / H.VID / "problems.json").read_text()) if p["type"] == "swap")
        self.assertEqual((sw["frame"], sw["last_old_frame"], sw["problems_version"]), (10, 9, 2))

    def test_unpaired_swap_entry_is_a_warning_in_the_summary(self):
        out = self.tmp / "out"
        edir = self.paths["algo_root"] / "eval_all" / "all"
        (edir / f"{H.VID}_vehicle.swaps.txt").write_text('"c.mp4" 9 7\n"c.mp4" 10 7\n"c.mp4" 30 7\n', encoding="utf-8")
        cfg = H.write_config(self.tmp / "cfg.yaml", self.paths, out)
        s = run(load_config(cfg, dry_run=True), cfg)
        self.assertEqual((s["by_type"]["swap"], s["swap_problems_unpaired"]), (2, 1))
        self.assertTrue(any("lone entry" in w for w in s["videos"][H.VID]["warnings"]))
        self.assertEqual(s["swap_last_old_before_0"], 0)

    def test_paired_swap_before_frame_zero_is_not_counted_as_unpaired(self):
        out = self.tmp / "out"
        edir = self.paths["algo_root"] / "eval_all" / "all"
        (edir / f"{H.VID}_vehicle.swaps.txt").write_text('"c.mp4" 0 7\n"c.mp4" 1 7\n', encoding="utf-8")
        cfg = H.write_config(self.tmp / "cfg.yaml", self.paths, out, frame_base=1)
        s = run(load_config(cfg, dry_run=True), cfg)
        self.assertEqual((s["by_type"]["swap"], s["swap_problems_unpaired"], s["swap_last_old_before_0"]), (1, 0, 1))
        self.assertTrue(any("before 0" in w for w in s["videos"][H.VID]["warnings"]))

    def test_tracking_dir_wins_and_eval_all_can_be_the_all_folder(self):
        out = self.tmp / "out"
        algo = self.paths["algo_root"]
        cfg = H.write_config(self.tmp / "cfg.yaml", self.paths, out,
                             eval_all=str(algo / "eval_all" / "all"),
                             tracking_dir=str(algo / "tracking_all"),
                             algo_root=str(self.tmp / "does_not_exist"))
        s = run(load_config(cfg, dry_run=True), cfg)
        self.assertEqual(s["n_problems"], 11)
        self.assertEqual(s["videos"][H.VID]["missing_eval_files"], [])

    def _add_prediction_only_id(self, vid: str) -> None:
        """A tracking file for vid (second folder), with no eval files and no video."""
        tdir = self.paths["algo_root"] / "tracking_all" / "exp2"
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / f"{vid}.txt").write_text(H.prediction_line(0, 7, H.BOXES[7]) + "\n", encoding="utf-8")

    def test_ids_come_from_predictions_csv_is_a_filter_and_eval_only_ids_are_skipped(self):
        # csv (with BOM, no Video_file column) lists 101 (predicted), 202 (nowhere), 303 (eval files only)
        self.paths["csv"].write_text("\ufeffid,Country\n101,SE\n202,SE\n303,SE\n", encoding="utf-8")
        edir = self.paths["algo_root"] / "eval_all" / "all"
        (edir / "303.track.txt").write_text(H.TRACK, encoding="utf-8")
        out = self.tmp / "out"
        cfg = H.write_config(self.tmp / "cfg.yaml", self.paths, out)
        s = run(load_config(cfg, dry_run=True), cfg)
        self.assertEqual(s["ids_with_predictions"], [H.VID])
        self.assertEqual(s["ids_with_eval"], [H.VID, "303"])
        self.assertEqual(s["ids_processed"], [H.VID])
        self.assertEqual(s["ids_eval_without_prediction"], ["303"])
        self.assertEqual(s["ids_without_eval"], [])
        self.assertEqual(sorted(s["videos"]), [H.VID])
        self.assertFalse((out / "problems" / "303").exists())
        self.assertFalse((out / "problems" / "202").exists())

    def test_without_csv_every_predicted_id_is_processed(self):
        self._add_prediction_only_id("202")
        out = self.tmp / "out"
        cfg = H.write_config(self.tmp / "cfg.yaml", self.paths, out, csv=None)
        s = run(load_config(cfg, dry_run=True), cfg)
        self.assertEqual(s["ids_processed"], sorted([H.VID, "202"]))

    def test_prediction_without_eval_gives_empty_problems_json(self):
        self._add_prediction_only_id("202")
        out = self.tmp / "out"
        cfg = H.write_config(self.tmp / "cfg.yaml", self.paths, out, csv=None)
        s = run(load_config(cfg), cfg)
        self.assertEqual(s["ids_without_eval"], ["202"])
        empty = s["videos"]["202"]
        self.assertEqual(empty["n_problems"], 0)
        self.assertEqual(sorted(empty["missing_eval_files"]), ["list_associations", "significant_switchs", "swaps", "track"])
        self.assertEqual(json.loads((out / "problems" / "202" / "problems.json").read_text()), [])
        self.assertEqual(s["videos_missing"], ["202"])          # no video 202 under videos_dir: listed, no crash
        self.assertFalse((out / "problem_set" / "videos" / "202").exists())
        self.assertTrue((out / "problem_set" / "videos" / H.VID / "meta.json").is_file())

    def test_video_found_by_id_with_upper_case_extension_in_a_subfolder(self):
        vids = self.tmp / "vids"
        (vids / "sub").mkdir(parents=True)
        shutil.copy(self.paths["video"], vids / "sub" / f"{H.VID}.MP4")
        out = self.tmp / "out"
        cfg = H.write_config(self.tmp / "cfg.yaml", self.paths, out, videos_dir=str(vids))
        s = run(load_config(cfg), cfg)
        self.assertEqual(s["videos_missing"], [])
        self.assertEqual(s["videos"][H.VID]["n_crops"], 35)
        meta = json.loads((out / "problem_set" / "videos" / H.VID / "meta.json").read_text())
        self.assertEqual(Path(meta["source"]["video_file"]).resolve(), (vids / "sub" / f"{H.VID}.MP4").resolve())

    def test_missing_video_is_listed_and_run_does_not_fail(self):
        empty = self.tmp / "empty_videos"
        empty.mkdir()
        out = self.tmp / "out"
        cfg = H.write_config(self.tmp / "cfg.yaml", self.paths, out, videos_dir=str(empty))
        s = run(load_config(cfg), cfg)
        self.assertEqual(s["videos_missing"], [H.VID])
        self.assertEqual(s["videos"][H.VID]["crops_skipped"], "video not found")
        self.assertEqual(s["n_problems"], 11)
        self.assertTrue((out / "problems" / H.VID / "problems.json").is_file())
        self.assertFalse((out / "problem_set").exists())

    def test_videos_dir_null_writes_problems_but_no_crops(self):
        out = self.tmp / "out"
        cfg = H.write_config(self.tmp / "cfg.yaml", self.paths, out, videos_dir=None)
        s = run(load_config(cfg), cfg)
        self.assertIsNone(s["videos_dir"])
        self.assertEqual(s["videos_missing"], [])
        self.assertEqual(s["videos"][H.VID]["crops_skipped"], "videos_dir not set")
        self.assertEqual(s["n_problems"], 11)
        self.assertFalse((out / "problem_set").exists())

    def test_config_keys(self):
        cfg_path = self.tmp / "cfg.yaml"
        base = {"csv": "c.csv", "eval_all": "e", "algo_root": "a", "out_dir": "o"}
        for missing in ("eval_all", "out_dir"):
            cfg_path.write_text(json_yaml({k: v for k, v in base.items() if k != missing}))
            with self.assertRaises(SystemExit):
                load_config(cfg_path)
        cfg_path.write_text(json_yaml({k: v for k, v in base.items() if k != "csv"}))
        cfg = load_config(cfg_path)                  # csv is optional
        self.assertIsNone(cfg["csv"])
        self.assertIsNone(cfg["videos_dir"])
        cfg_path.write_text(json_yaml({k: v for k, v in base.items() if k != "algo_root"}))
        with self.assertRaises(SystemExit):   # neither algo_root nor tracking_dir
            load_config(cfg_path)
        cfg_path.write_text(json_yaml({**base, "tracking_dir": "t", "algo_root": None}))
        self.assertEqual(load_config(cfg_path)["tracking_dir"], "t")
        cfg_path.write_text(json_yaml({**base, "frame_base": 2}))
        with self.assertRaises(SystemExit):
            load_config(cfg_path)
        cfg_path.write_text(json_yaml({**base, "frame_base": 1}))
        self.assertEqual(load_config(cfg_path)["frame_base"], 1)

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


class SwitchFrameRuleTest(unittest.TestCase):
    """Switch problems: K is a GT id, T = first frame of h2 in the tracking file, and crops follow T (not K)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="probex_switch_"))
        cls.paths = H.make_fixture(cls.tmp / "fx")
        cls.assoc = "({7}, {1})\n({8}, {2})\n"

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _tracking(self, spans):
        """spans: {hypo_id: (first_frame, last_frame)} with the fixture's boxes."""
        lines = ["# frame id x y w h score category quality assoc [31 x: visibility x y] vx vy svx svy"]
        for hid, (a, b) in spans.items():
            lines += [H.prediction_line(f, hid, H.BOXES[hid]) for f in range(a, b + 1)]
        return parse_tracking("\n".join(lines) + "\n")[0]

    def _export(self, tracking, window):
        records, _ = build_problems(H.VID, self.assoc, "30: 7-->8\n", None, None, tracking)
        problems = number_problems(H.VID, records)
        out = self.tmp / f"out_{window}_{len(records)}"
        meta = export_video_crops(H.VID, self.paths["video"], out, problems, tracking, window=window, crop_size=224,
                                  min_box_px=32, source={}, assoc=parse_associations(self.assoc)[0])
        return problems, meta

    def test_h1_ends_h2_starts_later_T_is_first_frame_of_h2_and_crops_follow(self):
        tracking = self._tracking({7: (0, 22), 8: (25, 59)})   # h1 ends at 22, h2 starts at 25
        problems, meta = self._export(tracking, window=5)
        (sw,) = [p for p in problems if p["type"] == "switch"]
        self.assertEqual((sw["problem_id"], sw["frame"], sw["hypo_ids"], sw["gt_ids"]), ("101_switch_1", 25, [7, 8], [30]))
        self.assertNotIn("note", sw)
        self.assertEqual([b["hypo_id"] for b in sw["boxes"]], [8])   # h1 has no box at T, h2 does
        tracks = {t["tracklet_id"]: t for t in meta["tracks"]}
        h1 = tracks["101_switch_1_7"]
        self.assertEqual([c["frame"] for c in h1["crops"]], [20, 21, 22])    # window 20..30, h1 has boxes only up to 22
        self.assertEqual(h1["crops"][-1]["frame_offset_to_event"], -3)
        self.assertTrue(all(c["frame"] <= 25 for c in h1["crops"]))
        h2 = tracks["101_switch_1_8"]
        self.assertEqual([c["frame"] for c in h2["crops"]], [25, 26, 27, 28, 29, 30])
        self.assertEqual(next(c for c in h2["crops"] if c["frame"] == 25)["role"], "event")
        self.assertEqual(next(c for c in h2["crops"] if c["frame"] == 25)["frame_offset_to_event"], 0)

    def test_switch_whose_h2_has_no_box_is_kept_with_note_and_no_crops(self):
        tracking = self._tracking({7: (0, 59)})                # hypo 8 never appears
        problems, meta = self._export(tracking, window=5)
        (sw,) = [p for p in problems if p["type"] == "switch"]
        self.assertEqual((sw["problem_id"], sw["frame"], sw["hypo_ids"], sw["gt_ids"]), ("101_switch_1", None, [7, 8], [30]))
        self.assertEqual(sw["note"], "switch hypo 8 has no box")
        self.assertEqual(sw["boxes"], [])
        self.assertFalse(any(t["problem_id"] == "101_switch_1" for t in meta["tracks"]))


class TrackingLayoutTest(unittest.TestCase):
    """Flat <tracking_dir>/<id>.txt and <tracking_dir>/<folder>/<id>.txt, timing files, duplicates, gap summaries."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="probex_layout_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.paths = H.make_fixture(self.tmp / "fx")
        self.algo = self.paths["algo_root"]
        self.flat = self.tmp / "flat"
        self.flat.mkdir()
        (self.flat / f"{H.VID}.txt").write_text(H.tracking_text(H.SWITCH_START), encoding="utf-8")

    def _cfg(self, tracking_dir: Path, out: Path, **extra) -> Path:
        return H.write_config(self.tmp / "cfg.yaml", self.paths, out, tracking_dir=str(tracking_dir),
                              algo_root=str(self.tmp / "does_not_exist"), **extra)

    def _pred(self, folder: Path, vid: str) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{vid}.txt").write_text(H.prediction_line(0, 7, H.BOXES[7]) + "\n", encoding="utf-8")

    def test_flat_layout_is_discovered(self):
        out = self.tmp / "out"
        cfg = self._cfg(self.flat, out)
        s = run(load_config(cfg, dry_run=True), cfg)
        self.assertEqual(s["tracking_layout"], {"flat": 1, "subfolder": 0})
        self.assertEqual(s["ids_with_predictions"], [H.VID])
        self.assertEqual(s["ids_processed"], [H.VID])
        self.assertEqual(s["n_problems"], 11)
        self.assertEqual(s["videos"][H.VID]["tracking_file"], str((self.flat / f"{H.VID}.txt").resolve()))

    def test_timing_file_is_ignored_and_counted(self):
        (self.flat / f"{H.VID}.time.txt").write_text("0 0.0\n1 0.1\n", encoding="utf-8")
        out = self.tmp / "out"
        cfg = self._cfg(self.flat, out)
        s = run(load_config(cfg, dry_run=True), cfg)
        self.assertEqual(s["timing_files_ignored"], 1)
        self.assertEqual(s["ids_with_predictions"], [H.VID])
        self.assertEqual(s["tracking_layout"]["flat"], 1)
        self.assertFalse(any("." in v for v in s["ids_processed"]))

    def test_both_layouts_with_same_id_is_an_error_for_that_id_logged_once(self):
        self._pred(self.flat / "exp1", H.VID)                 # same id as the flat file, in a subfolder
        self._pred(self.flat, "202")                           # a second, clean id
        out = self.tmp / "out"
        cfg = self._cfg(self.flat, out, csv=None)
        with self.assertLogs("problem_extractor", level="ERROR") as cm:
            s = run(load_config(cfg, dry_run=True), cfg)
        dup_lines = [r for r in cm.output if "several prediction files" in r]
        self.assertEqual(len(dup_lines), 1, cm.output)
        self.assertEqual(s["ids_duplicate_prediction"], [H.VID])
        self.assertEqual(s["ids_processed"], ["202"])
        self.assertTrue(s["videos"][H.VID]["errors"])
        self.assertFalse((out / "problems" / H.VID).exists())
        self.assertTrue((out / "problems" / "202" / "problems.json").is_file())

    def test_gap_lists_give_one_summary_line_each_and_full_list_in_json(self):
        for i in range(1, 13):
            (self.paths["algo_root"] / "eval_all" / "all" / f"30{i:02d}.track.txt").write_text(H.TRACK, encoding="utf-8")
            self._pred(self.flat / "exp2", f"40{i:02d}")
        out = self.tmp / "out"
        cfg = self._cfg(self.flat, out, csv=None)
        with self.assertLogs("problem_extractor", level="WARNING") as cm:
            s = run(load_config(cfg, dry_run=True), cfg)
        eval_gap = [r for r in cm.output if "no tracking prediction" in r]
        pred_gap = [r for r in cm.output if "have no eval files" in r]
        self.assertEqual(len(eval_gap), 1, cm.output)
        self.assertEqual(len(pred_gap), 1, cm.output)
        self.assertIn("first 10", eval_gap[0])
        self.assertIn("3001", eval_gap[0])
        self.assertNotIn("3011", eval_gap[0])
        self.assertEqual([r for r in cm.output if "3001" in r], eval_gap)   # no per-id line for these ids
        self.assertEqual(s["ids_eval_without_prediction"], [f"30{i:02d}" for i in range(1, 13)])
        self.assertEqual(s["ids_without_eval"], [f"40{i:02d}" for i in range(1, 13)])

    def test_eval_kinds_not_read_are_reported_and_not_used(self):
        edir = self.paths["algo_root"] / "eval_all" / "all"
        (edir / f"{H.VID}.significant_swaps.txt").write_text(H.SWAPS, encoding="utf-8")
        (edir / "102_vehicle.misses.txt").write_text("10 7\n", encoding="utf-8")
        (edir / "103.misses.txt").write_text("10 7\n", encoding="utf-8")
        out = self.tmp / "out"
        cfg = self._cfg(self.flat, out, csv=None)
        s = run(load_config(cfg, dry_run=True), cfg)
        self.assertEqual(s["eval_kinds_unused"], {"misses": 2, "significant_swaps": 1})
        self.assertEqual(s["ids_with_eval"], [H.VID])          # unread kinds do not make an id an eval id
        self.assertEqual(s["videos"][H.VID]["eval_files"]["swaps"], f"{H.VID}_vehicle.swaps.txt")


def json_yaml(d: dict) -> str:
    import yaml
    return yaml.safe_dump(d)


if __name__ == "__main__":
    unittest.main()
