"""event_eval on a tiny hand-made track set + templates (no video, no GPU). Expected values are worked out in the comments.

Video v1, T = 10, no window_frames in meta.json (fallback 60), road gate 10 m + 0 m/s in the main run. Embeddings (4-d):
E0 / E1 for the query hypotheses, G3 [.9,.1], G5 [1,0], G6 [.5,.5].
Problem p1 (swap, hypotheses 1 and 2):
  h1 = tracks 1_s1 (frames 6-8, id 10) + 1_s2 (frame 9 id 20, frame 10 = T id 20), all E0; query = frames 6-9 (4 crops,
       identity 10 by 3 votes to 1, the crop at T is NOT in it); last query crop (frame 9) at (0, 0) m, 15 m, 3 keypoints,
       kalman box (100, 100, 50, 60), no gap.
  h2 = frames 8, 9, 10 (id 20, E1); query = frames 8-9, last crop at (40, 0) m, 45 m, 20 keypoints, no kalman box, gap.
  At T: h1@T id 20 E0 (0,0) m in the kalman box;  h2@T id 20 E1 (40,0) m;  g3 id 10 G3 (5,0) m near the box;
  g5 id 20 G5 (30,0) m far from the box;  g6 no identity, no position, near the box.
  Scope minus_own, query h1 (identity 10): scores g5 1.0, g3 .994, g6 .707, h2@T 0. Rank of g3: no gate 2, motion (g5 out) 1,
       road (h2@T and g5 out) 1.   Query h2 (identity 20): g6 .707, g3 .110, then h1@T and g5 (0, smaller crop_uid first).
       Rank of the first positive: no gate / motion 3 (h1@T), road (h1@T and g3 out) 2.
  Scope all: h1 query: h1@T (own, 1.0) wins the tie with g5, g3 has rank 3; the own crop is not a positive (id 20 vs 10).
       h2 query: h2@T (own, 1.0) is top-1 and a positive.
  Scope others (g3, g5, g6): h1 rank of g3 2 (motion 1); h2 rank of g5 3.
Problem p2 (switch): h7 has a crop only after T, h8 has crops (frames 8-9) without identity, h11 has no crop.
Problem p3 (swap): h9 has identity 30, nobody in the gallery has it.  p4: switch without frame.  p5: miss_cov (ignored).
Pair counts (pos / neg / excluded) are worked out per query in test_pair_labels_and_gated_pairs.
"""
import contextlib
import csv
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from problem_extractor import event_eval as ee
from problem_extractor.event_eval import Crop, dist_bin, evaluate_query, kp_bin, query_identity
from reid_data import load_dataset
from reid_eval.common import write_json_atomic
from reid_eval.templates import save_video_npz, video_file

E0, E1 = [1, 0, 0, 0], [0, 1, 0, 0]
G3, G5, G6 = [.9, .1, 0, 0], [1, 0, 0, 0], [.5, .5, 0, 0]
KAL = [100, 100, 50, 60]


def crop(hypo, frame, ident, emb, bbox=(100, 100, 50, 60), pos=None, dist=None, nvis=None):
    c = {"frame": frame, "crop_file": f"crops/{hypo}/{frame}.jpg", "identity_id": ident, "bbox": list(bbox),
         "crop_transform": {"pad_x": 0, "pad_y": 0}, "position_reliable": pos is not None}
    if pos is not None:
        c["position_road_m"], c["distance_m"] = list(pos), dist
    if nvis is not None:
        c["keypoints"] = {"n_visible": nvis}
    return c, emb


def make_meta():
    return {
        "1_s1": (1, [crop(1, f, "10", E0) for f in (6, 7, 8)]),
        "1_s2": (1, [crop(1, 9, "20", E0, pos=(0, 0), dist=15.0, nvis=3), crop(1, 10, "20", E0, pos=(0, 0), dist=15.0)]),
        "2": (2, [crop(2, 8, "20", E1), crop(2, 9, "20", E1, pos=(40, 0), dist=45.0, nvis=20),
                  crop(2, 10, "20", E1, (130, 100, 50, 60), (40, 0), 45.0)]),
        "3": (3, [crop(3, 10, "10", G3, (110, 100, 50, 60), (5, 0), 12.0, 10)]),
        "5": (5, [crop(5, 10, "20", G5, (800, 100, 50, 60), (30, 0), 12.0, 10)]),
        "6": (6, [crop(6, 10, None, G6, (120, 100, 50, 60))]),
        "7": (7, [crop(7, 12, "10", E0)]),
        "8": (8, [crop(8, 8, None, E0), crop(8, 9, None, E0)]),
        "9": (9, [crop(9, 9, "30", E0)]),
    }


def hist(box, lost=()):
    return {"kalman_pred_box": box, "lost_frames": list(lost), "frames_with_box": []}


PROBLEMS = [
    {"problem_id": "p1", "type": "swap", "frame": 10, "hypo_ids": [1, 2], "gt_ids": [10, 20], "note": None,
     "history": {"1": hist(KAL), "2": hist(None, [7])}},
    {"problem_id": "p2", "type": "switch", "frame": 10, "hypo_ids": [7, 8, 11], "gt_ids": [10], "note": None,
     "history": {"7": hist(None), "8": hist(None), "11": hist(None)}},
    {"problem_id": "p3", "type": "swap", "frame": 10, "hypo_ids": [9], "gt_ids": [30], "note": None,
     "history": {"9": hist(None)}},
    {"problem_id": "p4", "type": "switch", "frame": None, "hypo_ids": [7, 12], "gt_ids": [10],
     "note": "switch hypo 12 has no box"},
    {"problem_id": "p5", "type": "miss_cov", "frame": 10, "hypo_ids": [], "gt_ids": [10], "note": None},
]


def write_video(root: Path, vid: str, tracks, problems, with_images=True, extra=None):
    folder = root / "videos" / vid
    emb, tlist, n = {}, [], 0
    for tid, (hypo, items) in tracks.items():
        crops = []
        for c, e in items:
            crops.append(c)
            emb[f"{vid}/{c['crop_file']}"] = np.array(e, np.float32)
            if with_images:
                p = folder / c["crop_file"]
                p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(p), np.full((224, 224, 3), 20 * hypo, np.uint8))
        n += len(crops)
        t = {"track_id": tid, "hypo_id": hypo, "tracklet_id": f"{vid}_{tid}", "identity_id": None, "crops": crops}
        tlist.append(t)
    meta = {"video_id": vid, "n_crops": n, "n_tracks": len(tlist), "tracks": tlist, "problems": problems,
            "calibration": {"available": True}, **(extra or {})}
    (folder).mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return emb


def write_templates(data: Path, tdir: Path, vid: str, emb: dict, split="validation", order=None):
    recs = load_dataset(data, video_ids=[vid], verbose=False, check_files=False, sample_images=0)
    if order:
        recs = order(recs)
    save_video_npz(video_file(tdir, split, vid), [emb[r.crop_uid] for r in recs], [r.crop_uid for r in recs],
                   [r.tracklet_id for r in recs], [r.frame for r in recs])
    write_json_atomic(tdir / "manifest.json", {"model_name": "t", "preproc_mode": "letterbox", "split_sha256": "x"})


def cos(a, b):
    a, b = np.array(a, float), np.array(b, float)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def brute_auc(pos, neg):
    return float(np.mean([1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg]))


MO = "minus_own_"


class EventEvalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="probex_ee_"))
        cls.data, cls.tdir = cls.tmp / "track_set", cls.tmp / "templates" / "t__letterbox"
        emb = write_video(cls.data, "v1", make_meta(), PROBLEMS)
        write_video(cls.data, "v2", {"1": (1, [crop(1, 1, "5", E0)])}, [PROBLEMS[0]], with_images=False)  # no template
        write_templates(cls.data, cls.tdir, "v1", emb)
        cls.out = cls.tmp / "out"
        cls.res = ee.run(cls.data, cls.tdir, cls.out, gate_radius=100, gate_road=10, gate_road_speed=0, topk=3)
        cls.rows = {(r["problem_id"], int(r["hypo"])): r for r in csv_rows(cls.out / "event_results.csv")}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_query_never_contains_the_crop_at_T(self):
        r = self.rows[("p1", 1)]
        self.assertEqual((r["identity"], r["n_query_crops"], r["last_frame"], r["status"]), ("10", "4", "9", "scored"))
        self.assertEqual(self.rows[("p1", 2)]["n_query_crops"], "2")
        self.assertEqual(self.rows[("p1", 2)]["identity"], "20")

    def test_gallery_scopes(self):
        r1, r2 = self.rows[("p1", 1)], self.rows[("p1", 2)]
        self.assertEqual([r1[f"n_gallery_{s}"] for s in ee.SCOPES], ["4", "5", "3"])        # minus_own, all, others
        self.assertEqual([r1[f"n_positive_{s}"] for s in ee.SCOPES], ["1", "1", "1"])
        self.assertEqual([r2[f"n_positive_{s}"] for s in ee.SCOPES], ["2", "3", "1"])       # h1@T and g5; h2@T too when all

    def test_own_crop_columns(self):
        r1, r2 = self.rows[("p1", 1)], self.rows[("p1", 2)]
        self.assertEqual((r1["own_at_T_is_positive"], r1["top1_is_own"]), ("False", "True"))
        self.assertEqual((r2["own_at_T_is_positive"], r2["top1_is_own"]), ("True", "True"))
        self.assertEqual(r1["all_rank_mean_none"], "3")        # the own crop (id 20, tie with g5 on 1.0) hides the positive g3
        self.assertEqual(r1["all_top1_mean_none"], "False")
        self.assertEqual(r2["all_top1_mean_none"], "True")     # own continuation is correct here
        self.assertEqual(r1[MO + "rank_mean_none"], "2")
        self.assertEqual(self.res["scopes"]["all"]["top1_is_own"], {"n": 2, "rate": 1.0})
        self.assertEqual(self.rows[("p3", 9)]["own_at_T_is_positive"], "")                 # h9 has no crop at T

    def test_skipped_reasons(self):
        self.assertEqual(self.rows[("p2", 7)]["status"], ee.SCOPE_NO_CROP)       # only a crop after T
        self.assertEqual(self.rows[("p2", 11)]["status"], ee.SCOPE_NO_CROP)      # no crop at all
        self.assertEqual(self.rows[("p2", 8)]["status"], ee.SCOPE_NO_ID)
        self.assertEqual(self.rows[("p3", 9)]["status"], ee.NO_POSITIVE)
        self.assertEqual(ee.SCOPE_NO_CROP, "no history crop before T")
        self.assertEqual(len(self.rows), 6)                                       # p4 (no frame) and p5 (miss) have no query
        for scope in ee.SCOPES:
            self.assertEqual(self.res["scopes"][scope]["skipped"], {ee.SCOPE_NO_CROP: 2, ee.SCOPE_NO_ID: 1, ee.NO_POSITIVE: 1})
        self.assertEqual(self.res["overall"], self.res["scopes"]["minus_own"])
        self.assertEqual((self.res["n_problems"], self.res["n_no_frame"]), (3, 1))

    def test_ranks_per_gate_setting_headline(self):
        want = {("p1", 1): {"none": 2, "motion": 1, "road": 1, "motion_road": 1},
                ("p1", 2): {"none": 3, "motion": 3, "road": 2, "motion_road": 2}}
        for key, ranks in want.items():
            for s, rank in ranks.items():
                self.assertEqual(int(self.rows[key][f"{MO}rank_mean_{s}"]), rank, (key, s))
                self.assertEqual(self.rows[key][f"{MO}top1_mean_{s}"], str(rank == 1), (key, s))
                self.assertEqual(self.rows[key][f"{MO}top3_mean_{s}"], str(rank <= 3), (key, s))

    def test_overall_metrics(self):
        s = self.res["overall"]["settings"]
        self.assertEqual(self.res["overall"]["n_scored"], 2)
        self.assertEqual([s[g]["top1_mean"] for g in ee.SETTINGS], [0.0, 0.5, 0.5, 0.5])
        self.assertEqual([s[g]["mean_rank_mean"] for g in ee.SETTINGS], [2.5, 2.0, 1.5, 1.5])
        self.assertEqual(s["none"]["top3_mean"], 1.0)
        self.assertIsNone(s["none"]["tar_at_far_1pct"])                           # fewer than 100 negatives
        a, o = self.res["scopes"]["all"]["settings"], self.res["scopes"]["others"]["settings"]
        self.assertEqual(list(a), ["none", "motion"])
        self.assertEqual([a[g]["top1_mean"] for g in a], [0.5, 0.5])
        self.assertEqual([a[g]["mean_rank_mean"] for g in a], [2.0, 1.5])
        self.assertEqual([o[g]["top1_mean"] for g in o], [0.0, 0.5])
        self.assertEqual([o[g]["mean_rank_mean"] for g in o], [2.5, 2.0])

    def test_pair_labels_and_gated_pairs(self):
        # (pos, neg, excluded) per query, p1 h1 + p1 h2 + p2 h8 (no identity) + p3 h9; scope minus_own, none:
        # h1 (5, 7, 4)  h2 (4, 2, 2)  h8 (0, 0, 10)  h9 (0, 4, 1)
        def counts(scope, setting):
            m = self.res["scopes"][scope]["settings"][setting]
            return m["n_pos"], m["n_neg"], m["n_excluded"]
        self.assertEqual(counts("minus_own", "none"), (9, 13, 17))
        self.assertEqual(counts("minus_own", "motion")[:2], (8, 10))               # h1: g5 out
        self.assertEqual(counts("minus_own", "road")[:2], (5, 5))                  # h1: h2@T, g5 out; h2: h1@T, g3 out
        self.assertEqual(counts("minus_own", "motion_road")[:2], (5, 5))
        self.assertEqual(counts("all", "none"), (12, 16, 17))
        self.assertEqual(counts("all", "motion")[:2], (11, 13))
        self.assertEqual(counts("others", "none"), (6, 10, 17))
        self.assertEqual(counts("others", "motion")[:2], (5, 7))

    def test_pair_auc_against_brute_force(self):
        c3, d3 = cos(E0, G3), cos(E1, G3)
        pos = [c3] * 3 + [0, 1] + [0] * 4
        neg = [0] * 3 + [1] * 3 + [c3] + [d3] * 2 + [1, 0, c3, 1]
        self.assertAlmostEqual(self.res["overall"]["settings"]["none"]["auc"], brute_auc(pos, neg), places=6)

    def test_breakdown_bins_lost_type_video(self):
        r1, r2 = self.rows[("p1", 1)], self.rows[("p1", 2)]
        self.assertEqual((r1["dist_bin"], r1["kp_bin"], r1["lost"], r1["kalman"]), ("<20 m", "0-5", "False", "True"))
        self.assertEqual((r2["dist_bin"], r2["kp_bin"], r2["lost"], r2["kalman"]), (">=40 m", "16-31", "True", "False"))
        self.assertEqual(self.rows[("p3", 9)]["dist_bin"], "unknown")
        b = self.res["breakdowns"]
        self.assertEqual(b["type"]["swap"]["n_scored"], 2)
        self.assertEqual(b["type"]["switch"]["n_scored"], 0)
        self.assertEqual(b["distance"]["<20 m"]["n_scored"], 1)
        self.assertEqual(b["distance"][">=40 m"]["settings"]["none"]["top1_mean"], 0.0)
        self.assertEqual(b["lost"]["any gap in window"]["n_scored"], 1)
        self.assertEqual(b["keypoints"]["16-31"]["n_scored"], 1)
        self.assertEqual(list(b["video"]), ["v1"])
        self.assertEqual(list(b["set"]), ["validation"])

    def test_bin_edges(self):
        self.assertEqual([dist_bin(x) for x in (None, 0, 19.99, 20, 39.9, 40)], ["unknown", "<20 m", "<20 m", "20-40 m", "20-40 m", ">=40 m"])
        self.assertEqual([kp_bin(x) for x in (None, 0, 5, 6, 10, 11, 15, 16, 31, 32)],
                         ["unknown", "0-5", "0-5", "6-10", "6-10", "11-15", "11-15", "16-31", "16-31", "unknown"])

    def test_report(self):
        self.assertEqual(self.res["videos_skipped"], ["v2"])
        self.assertEqual(self.res["videos_evaluated"], ["v1"])
        report = (self.out / "report.md").read_text(encoding="utf-8")
        self.assertIn("skipped: 1 (v2)", report)
        self.assertIn("top-1 motion+road", report)
        self.assertIn("## Headline: gallery scope minus_own", report)
        self.assertIn("### Scope all", report)
        self.assertIn("### Scope others", report)
        self.assertIn("Inflated: the tracker's own continuation is in the gallery", report)
        self.assertIn("is the query's own crop in 100.0% of the scored queries (n=2)", report)
        self.assertIn("Scored / queries per type: swap 2 of 3, switch 0 of 3", report)
        self.assertIn("50.0% (n=2)", report)
        self.assertIn("(9 pos / 13 neg pairs)", report)
        self.assertIn("(13 neg)", report)
        self.assertIn("## By split set", report)
        self.assertIn("FALLBACK", report)                                         # the fixture has no window_frames

    def test_outputs(self):
        for f in ("report.md", "event_results.csv", "per_video.csv", "metrics.json", "config.yaml", "sheets/v1/index.md"):
            self.assertTrue((self.out / f).is_file(), f)
        self.assertEqual(json.loads((self.out / "metrics.json").read_text())["overall"]["n_scored"], 2)
        cfg = (self.out / "config.yaml").read_text()
        for key in ("manifest_sha256", "headline_scope: minus_own", "gate_road_speed_mps", "window_source: fallback"):
            self.assertIn(key, cfg)
        self.assertNotIn("gallery:", cfg)
        self.assertEqual([r["video_id"] for r in csv_rows(self.out / "per_video.csv")], ["v1", "TOTAL validation", "TOTAL"])

    def test_headline_line_is_minus_own(self):
        line = ee.headline(self.res)
        self.assertIn("scope=minus_own", line)
        self.assertIn("top1_mean_none=0.0", line)

    def test_sheet_is_a_readable_jpeg(self):
        path = self.out / "sheets" / "v1" / "p1.jpg"
        self.assertEqual(path.read_bytes()[:2], b"\xff\xd8")
        img = cv2.imread(str(path))
        self.assertIsNotNone(img)
        self.assertEqual(img.ndim, 3)
        self.assertGreater(img.shape[0], 100)
        index = (self.out / "sheets" / "v1" / "index.md").read_text(encoding="utf-8")
        self.assertIn("p1.jpg", index)
        self.assertNotIn("p4", index)                                             # no frame: no sheet
        self.assertFalse((self.out / "sheets" / "v2").exists())

    def test_refuses_existing_output(self):
        with self.assertRaises(SystemExit):
            ee.run(self.data, self.tdir, self.out)

    def test_no_gallery_option(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            ee.main(["--dataset", "x", "--templates", "y", "--out", "z", "--gallery", "all"])


def switch_video(root: Path, tdir: Path, vid="s", split="validation", extra=None):
    """T = 10. h1 ends at 9 (id 10, E0; an old crop at frame 2 has id 99); h2 is the new hypothesis, first seen at T (id 10,
    E0); h3 at T has identity 20 (E1). Switch s1 lists h1 twice and h2."""
    tracks = {"1": (1, [crop(1, 2, "99", E1), crop(1, 6, "10", E0), crop(1, 7, "10", E0), crop(1, 8, "10", E0), crop(1, 9, "10", E0)]),
              "2": (2, [crop(2, 10, "10", E0)]), "3": (3, [crop(3, 10, "20", E1)])}
    prob = {"problem_id": "s1", "type": "switch", "frame": 10, "hypo_ids": [1, 1, 2], "gt_ids": [10], "note": None,
            "history": {"1": hist(None), "2": hist(None)}}
    emb = write_video(root, vid, tracks, [prob], with_images=False, extra=extra)
    write_templates(root, tdir, vid, emb, split=split)


class ScopesOnASwitchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="probex_ee3_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.data, self.tdir = self.tmp / "ts", self.tmp / "t"
        switch_video(self.data, self.tdir, extra={"window_frames": 5})
        self.res = ee.run(self.data, self.tdir, self.tmp / "out", sheets=False)
        self.rows = {int(r["hypo"]): r for r in csv_rows(self.tmp / "out" / "event_results.csv")}

    def test_h2_at_T_is_the_positive_under_minus_own(self):
        r = self.rows[1]                                                           # hypo 1 listed twice = one query
        self.assertEqual(len(self.rows), 2)
        self.assertEqual((r["status"], r["identity"], r["n_gallery_minus_own"], r["n_positive_minus_own"]), ("scored", "10", "2", "1"))
        self.assertEqual(r[MO + "top1_mean_none"], "True")                         # h2@T (id 10, cosine 1.0)
        self.assertEqual(self.rows[2]["status"], ee.SCOPE_NO_CROP)                 # h2 has nothing before T
        self.assertEqual(self.res["overall"]["n_scored"], 1)

    def test_all_adds_nothing_without_an_own_crop_at_T_and_others_has_no_positive(self):
        r = self.rows[1]
        self.assertEqual((r["own_at_T_is_positive"], r["top1_is_own"]), ("", "False"))   # h1 has no crop at T
        self.assertEqual((r["n_gallery_others"], r["n_positive_others"]), ("1", "0"))   # only h3@T (id 20) is left: the 5b scope
        self.assertEqual(self.res["scopes"]["others"]["skipped"], {ee.SCOPE_NO_CROP: 1, ee.NO_POSITIVE: 1})
        self.assertEqual(self.res["scopes"]["all"]["n_scored"], 1)

    def test_window_from_meta_limits_the_query(self):
        self.assertEqual((self.res["windows"], self.rows[1]["n_query_crops"]), ([5], "4"))   # the crop at frame 2 is out
        self.assertIn("window_source: meta", (self.tmp / "out" / "config.yaml").read_text())
        res = ee.run(self.data, self.tdir, self.tmp / "out2", sheets=False, window=60)          # --window overrides meta.json
        self.assertEqual(res["windows"], [60])
        rows = {int(r["hypo"]): r for r in csv_rows(self.tmp / "out2" / "event_results.csv")}
        self.assertEqual((rows[1]["n_query_crops"], rows[1]["identity"]), ("5", "10"))           # 4 votes to 1
        self.assertIn("window_source: override", (self.tmp / "out2" / "config.yaml").read_text())


class TwoSetsTest(unittest.TestCase):
    def test_breakdown_and_totals_by_split_set(self):
        tmp = Path(tempfile.mkdtemp(prefix="probex_ee4_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        data, tdir = tmp / "ts", tmp / "t"
        emb = write_video(data, "v1", make_meta(), PROBLEMS, with_images=False)
        write_templates(data, tdir, "v1", emb)
        switch_video(data, tdir, "s", "test")
        res = ee.run(data, tdir, tmp / "out", sheets=False)
        sets = res["breakdowns"]["set"]
        self.assertEqual(list(sets), ["test", "validation"])
        self.assertEqual((sets["validation"]["n_queries"], sets["test"]["n_queries"]), (6, 2))
        rows = {r["video_id"]: r for r in csv_rows(tmp / "out" / "per_video.csv")}
        self.assertEqual(list(rows), ["s", "v1", "TOTAL test", "TOTAL validation", "TOTAL"])
        self.assertEqual([rows[k]["n_queries"] for k in ("TOTAL test", "TOTAL validation", "TOTAL")], ["2", "6", "8"])
        self.assertEqual((rows["s"]["set"], rows["v1"]["set"]), ("test", "validation"))


class RoadGateTest(unittest.TestCase):
    """The allowed road distance is gate_road_m + speed * (T - last query frame) / fps."""

    def query(self, gap, fps=30.0):
        def c(uid, hypo, frame, pos):
            return Crop(uid, Path(uid), frame, hypo, "10", (0, 0, 1, 1), pos, 10.0, None)
        emb = {"q": np.array(E0, np.float32), "g": np.array(E0, np.float32)}
        prob = {"problem_id": "p", "type": "swap", "frame": 100, "hypo_ids": [1], "gt_ids": [], "note": None}
        return evaluate_query("v", prob, 1, [c("q", 1, 100 - gap, (0.0, 0.0))], [c("g", 3, 100, (8.0, 0.0))], emb,
                              100, 3.0, 40.0, fps)

    def test_one_frame_gap_is_too_short_for_8_m_and_fifteen_frames_allow_it(self):
        short, long_ = self.query(1), self.query(15)
        self.assertAlmostEqual(short.row["road_allowed_m"], 3 + 40 / 30)           # 4.33 m < 8 m: gated out
        self.assertAlmostEqual(long_.row["road_allowed_m"], 3 + 40 * 15 / 30)      # 23 m >= 8 m: kept
        self.assertFalse(short.gallery[0].road_ok)
        self.assertTrue(long_.gallery[0].road_ok)
        self.assertFalse(short.row[MO + "top1_mean_road"])
        self.assertTrue(long_.row[MO + "top1_mean_road"])

    def test_fps_scales_the_gap(self):
        self.assertTrue(self.query(1, fps=2.0).gallery[0].road_ok)                 # 1 frame at 2 fps = 0.5 s = 20 m + 3

    def test_fps_comes_from_meta_crop_params(self):
        tmp = Path(tempfile.mkdtemp(prefix="probex_ee5_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        for fps, expect in ((30, 3 + 40 / 30), (10, 3 + 40 / 10)):
            data, tdir = tmp / f"ts{fps}", tmp / f"t{fps}"
            emb = write_video(data, "v1", make_meta(), PROBLEMS, with_images=False, extra={"crop_params": {"effective_fps": fps}})
            write_templates(data, tdir, "v1", emb)
            ee.run(data, tdir, tmp / f"o{fps}", sheets=False)
            row = next(r for r in csv_rows(tmp / f"o{fps}" / "event_results.csv") if r["problem_id"] == "p1" and r["hypo"] == "1")
            self.assertAlmostEqual(float(row["road_allowed_m"]), expect)           # last query crop at 9, T = 10


class OtherCasesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="probex_ee2_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_misaligned_template_is_refused(self):
        data, tdir = self.tmp / "ts", self.tmp / "t"
        emb = write_video(data, "v1", make_meta(), PROBLEMS, with_images=False)
        write_templates(data, tdir, "v1", emb, order=lambda recs: recs[::-1])
        with self.assertRaisesRegex(ValueError, "templates do not match"):
            ee.run(data, tdir, self.tmp / "out", sheets=False)

    def test_old_track_set_without_problems_is_refused(self):
        data, tdir = self.tmp / "ts", self.tmp / "t"
        emb = write_video(data, "v1", make_meta(), PROBLEMS, with_images=False)
        meta = json.loads((data / "videos/v1/meta.json").read_text())
        del meta["problems"]
        (data / "videos/v1/meta.json").write_text(json.dumps(meta))
        write_templates(data, tdir, "v1", emb)
        with self.assertRaisesRegex(SystemExit, "no `problems`"):
            ee.run(data, tdir, self.tmp / "out")

    def test_no_sheets_option(self):
        data, tdir = self.tmp / "ts", self.tmp / "t"
        emb = write_video(data, "v1", make_meta(), PROBLEMS, with_images=False)
        write_templates(data, tdir, "v1", emb)
        res = ee.run(data, tdir, self.tmp / "out", sheets=False)
        self.assertFalse((self.tmp / "out" / "sheets").exists())
        self.assertFalse(res["sheets"]["enabled"])

    def test_no_sheets_line_report_and_stdout(self):
        data, tdir = self.tmp / "ts", self.tmp / "t"
        emb = write_video(data, "v1", make_meta(), PROBLEMS, with_images=False)
        write_templates(data, tdir, "v1", emb)
        argv = ["--dataset", str(data), "--templates", str(tdir), "--out", str(self.tmp / "o1"), "--no-sheets"]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            ee.main(argv)
        self.assertIn("no sheets written, reason: `--no-sheets`", out.getvalue())
        self.assertIn("no sheets written, reason: `--no-sheets`", (self.tmp / "o1" / "report.md").read_text(encoding="utf-8"))

    def test_sheet_write_error_is_reported_and_the_evaluation_goes_on(self):
        data, tdir = self.tmp / "ts", self.tmp / "t"
        emb = write_video(data, "v1", make_meta(), PROBLEMS, with_images=False)
        write_templates(data, tdir, "v1", emb)
        with mock.patch.object(ee, "write_sheets", side_effect=RuntimeError("disk full")), contextlib.redirect_stderr(io.StringIO()):
            res = ee.run(data, tdir, self.tmp / "o2")
        self.assertEqual(ee.no_sheets_line(res["sheets"]), "no sheets written, reason: write errors (v1: disk full)")
        self.assertIn("no sheets written, reason: write errors (v1: disk full)", (self.tmp / "o2" / "report.md").read_text(encoding="utf-8"))
        self.assertTrue((self.tmp / "o2" / "event_results.csv").exists())

    def test_no_sheets_line_reasons(self):
        sh = {"enabled": True, "off_reason": "`--no-sheets`", "n": 0, "dropped": 0, "videos": {}}
        line = ee.no_sheets_line
        self.assertIsNone(line({**sh, "n": 2}))
        self.assertEqual(line({**sh, "enabled": False}), "no sheets written, reason: `--no-sheets`")
        self.assertEqual(line({**sh, "dropped": 3}), "no sheets written, reason: all 3 dropped by --max-sheets")
        self.assertEqual(line(sh), "no sheets written, reason: no swap / switch problem with an event frame in the evaluated videos")
        self.assertEqual(line({**sh, "n_problems": 5, "skip_text": "no gallery track"}),
                         "no sheets written, reason: 5 problems with an event frame, all skipped: no gallery track")
        err = {f"v{i}": {"n": 0, "dropped": 0, "error": f"e{i}"} for i in range(5)}
        self.assertEqual(line({**sh, "videos": err}), "no sheets written, reason: write errors (v0: e0; v1: e1; v2: e2; ... 2 more)")

    def test_videos_are_read_one_at_a_time(self):
        data, tdir = self.tmp / "ts", self.tmp / "t"
        emb = write_video(data, "v1", make_meta(), PROBLEMS, with_images=False)
        write_templates(data, tdir, "v1", emb)
        switch_video(data, tdir, "s", "test")
        with mock.patch.object(ee, "evaluate_video", wraps=ee.evaluate_video) as ev:
            ee.run(data, tdir, self.tmp / "out", sheets=False)
        self.assertEqual(ev.call_count, 2)                                         # one video evaluated at a time, in video order
        self.assertEqual([c.args[0] for c in ev.call_args_list], ["s", "v1"])

    def test_gate_that_removes_every_candidate_is_a_miss(self):
        def c(uid, hypo, ident, bbox):
            return Crop(uid, Path(uid), 10, hypo, ident, bbox, None, None, None)
        emb = {"q": np.array(E0, np.float32), "g": np.array(E0, np.float32)}
        prob = {"problem_id": "p", "type": "swap", "frame": 10, "hypo_ids": [1], "gt_ids": [], "note": None,
                "history": {"1": {"kalman_pred_box": KAL, "lost_frames": []}}}
        q = evaluate_query("v", prob, 1, [c("q", 1, "10", KAL)], [c("g", 3, "10", (900, 900, 50, 60))], emb, 100, 10)
        self.assertEqual(q.row["status"], ee.SCORED)
        self.assertEqual((q.row[MO + "top1_mean_none"], q.row[MO + "top1_mean_motion"], q.row[MO + "rank_mean_motion"]), (True, False, None))
        self.assertFalse(q.row[MO + "top3_mean_motion_road"])

    def test_query_identity_ties_go_to_the_smaller_id_in_numeric_order(self):
        def cs(*ids):
            return [Crop(f"c{i}", Path("c"), n, 1, i, (0, 0, 1, 1), None, None, None) for n, i in enumerate(ids)]
        self.assertEqual(query_identity(cs("9", "10")), "9")
        self.assertEqual(query_identity(cs("10", "2")), "2")                      # not "10" (lexical order)
        self.assertEqual(query_identity(cs("10", "10", "2")), "10")
        self.assertIsNone(query_identity(cs(None)))


def csv_rows(path: Path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    unittest.main()
