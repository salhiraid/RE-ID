"""temporal_eval on tiny hand-built videos; every number below is worked out by hand (comments give the pairs).

Video v1, max lag 3, d-bin edges (1, 5) -> bins "<1", "1-5", ">=5", "unknown"; fps 30 (not in meta.json), gate 3 m + 40 m/s * k / fps.
Embeddings E0 [1,0,0], E1 [0,1,0], E2 [0,0,1], X [.6,.8,0].  Crops (hypo, identity, embedding, road position):
  frame 1: a1 (1, "1", E0, unknown)   b1 (2, "2", E1, (3,0))
  frame 2: a2 (1, "1", E0, (.5,0))    b2 (2, "2", E1, (3,0))    x2 (5, "1", X, (20,0))
  frame 3: a3 (1, "1", E0, (0,0))     b3 (2, "2", E1, (3,0))    c3 (3, None, E2, (10,0))
Frames T with queries: 2 (lag 1: frame 1) and 3 (lag 1: frame 2, lag 2: frame 1; lag 3 = frame 0 does not exist).
Lag 1, pairs (query, gallery) = score, d, own?:
  T=2: a1-a2 pos 1.0 unknown own | a1-b2 neg 0 unknown | a1-x2 pos .6 unknown | b1-a2 neg 0 d2.5 | b1-b2 pos 1.0 d0 own | b1-x2 neg .8 d17
  T=3: a2-a3 pos 1.0 d.5 own | a2-b3 neg 0 d2.5 | b2-a3 neg 0 d3 | b2-b3 pos 1.0 d0 own | x2-a3 pos .6 d20 | x2-b3 neg .8 d17
       (c3 has no identity: its 3 pairs are excluded)
  -> scope all 6 pos 6 neg, AUC (4 pos of 1.0 beat 6 neg; 2 pos of .6 beat 4, lose to 2) = 32/36; cross_track (no own) 2 pos 6 neg, AUC 4/6.
Lag 2 (T=3, frame 1): a1-a3 pos 1.0 unknown own | a1-b3 neg 0 unknown | b1-a3 neg 0 d3 | b1-b3 pos 1.0 d0 own
  -> all 2 pos 2 neg AUC 1.0; cross_track 0 pos 2 neg (AUC n/a).
"""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from problem_extractor import temporal_eval as te
from problem_extractor.event_eval import Crop
from problem_extractor.tests.test_event_eval import crop, csv_rows, write_templates, write_video

E0, E1, E2, X = [1, 0, 0], [0, 1, 0], [0, 0, 1], [.6, .8, 0]
EDGES = (1, 5)
# name: (hypo, frame, identity, embedding, position)
SPEC = {"a1": (1, 1, "1", E0, None), "b1": (2, 1, "2", E1, (3, 0)),
        "a2": (1, 2, "1", E0, (.5, 0)), "b2": (2, 2, "2", E1, (3, 0)), "x2": (5, 2, "1", X, (20, 0)),
        "a3": (1, 3, "1", E0, (0, 0)), "b3": (2, 3, "2", E1, (3, 0)), "c3": (3, 3, None, E2, (10, 0))}


def objects(spec=SPEC, vid="v1"):
    crops, emb = {}, {}
    for name, (hypo, frame, ident, e, pos) in spec.items():
        uid = f"{vid}/{name}"
        crops[uid] = Crop(uid, Path(uid), frame, hypo, ident, (0, 0, 1, 1), pos, None, None)
        emb[uid] = np.array(e, np.float32)
    return crops, emb


def scan(spec=SPEC, n_lag=3, t_step=1, gate_m=3.0, gate_speed=40.0, fps=30.0):
    crops, emb = objects(spec)
    return te.summarise(te.scan_video(crops, emb, fps, n_lag, t_step, EDGES, gate_m, gate_speed))


class ScanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = scan()["scopes"]

    def test_lag_assignment_and_counts(self):
        a, c = self.s["all"]["per_lag"], self.s["cross_track"]["per_lag"]
        self.assertEqual([(r["n_pos"], r["n_neg"]) for r in a], [(6, 6), (2, 2), (0, 0)])    # frame 0 does not exist: lag 3 empty
        self.assertEqual([(r["n_pos"], r["n_neg"]) for r in c], [(2, 6), (0, 2), (0, 0)])
        self.assertEqual([r["own_pos"] for r in a], [4, 2, 0])                                 # own_track pairs, only in `all`
        self.assertEqual([r["own_neg"] for r in a], [0, 0, 0])
        self.assertEqual(self.s["all"]["overall"]["n_pos"], 8)

    def test_null_identity_excluded(self):
        total = sum(r["n_pos"] + r["n_neg"] for r in self.s["all"]["per_lag"])
        self.assertEqual(total, 16)                       # 6+6 (lag 1) + 2+2 (lag 2); the 3+3+2 pairs with c3 are not counted

    def test_pair_auc_tar_and_positive_rate(self):
        a, c = self.s["all"]["per_lag"], self.s["cross_track"]["per_lag"]
        self.assertAlmostEqual(a[0]["auc"], 32 / 36, places=3)
        self.assertAlmostEqual(c[0]["auc"], 4 / 6, places=3)
        self.assertAlmostEqual(a[1]["auc"], 1.0, places=3)
        self.assertIsNone(c[1]["auc"])                                                        # no positive
        self.assertAlmostEqual(a[0]["pos_rate"], 0.5)
        self.assertAlmostEqual(c[0]["pos_rate"], 0.25)
        self.assertIsNone(a[0]["tar_at_far_1pct"])                                            # fewer than 100 negatives

    def test_d_bins_with_unknown_positions(self):
        # all lags, scope all: "<1" 4 pos 0 neg; "1-5" 0 pos 4 neg; ">=5" 1 pos 2 neg (x2-a3 .6 vs the two .8); unknown 3 pos 2 neg
        got = [(r["n_pos"], r["n_neg"]) for r in self.s["all"]["per_dbin"]]
        self.assertEqual(got, [(4, 0), (0, 4), (1, 2), (3, 2)])
        self.assertAlmostEqual(self.s["all"]["per_dbin"][2]["auc"], 0.0)
        self.assertAlmostEqual(self.s["all"]["per_dbin"][2]["pos_rate"], 1 / 3)
        self.assertAlmostEqual(self.s["all"]["per_dbin"][3]["auc"], 1.0, places=3)
        cross = [(r["n_pos"], r["n_neg"]) for r in self.s["cross_track"]["per_dbin"]]
        self.assertEqual(cross, [(0, 0), (0, 4), (1, 2), (1, 2)])
        self.assertEqual(te.dbin_labels(EDGES), ["<1", "1-5", ">=5", "unknown"])

    def test_cells_lag_by_dbin(self):
        cell = self.s["all"]["per_cell"]
        self.assertEqual([(r["n_pos"], r["n_neg"]) for r in cell[0]], [(3, 0), (0, 3), (1, 2), (2, 1)])    # lag 1
        self.assertEqual([(r["n_pos"], r["n_neg"]) for r in cell[1]], [(1, 0), (0, 1), (0, 0), (1, 1)])    # lag 2
        self.assertEqual(sum(r["n_pos"] for row in cell for r in row), 8)

    def test_top1_scored_and_gate(self):
        t = lambda sc, k: self.s[sc]["per_lag"][k]["top"]
        # lag 1, all: scored a1 b1 a2 b2 x2 = 5; x2's best is b3 (.8 > .6): 4 hits; the distance gate (4.33 m) removes every
        # candidate of x2 (d 20, 17, 10), still a miss
        self.assertEqual((t("all", 0)["none"]["n_scored"], t("all", 0)["none"]["n_hit"]), (5, 4))
        self.assertEqual((t("all", 0)["dist"]["n_scored"], t("all", 0)["dist"]["n_hit"]), (5, 4))
        # lag 1, cross_track: scored a1 (hit, x2 is its positive) and x2 (miss); b1 a2 b2 have no positive outside their track
        self.assertEqual((t("cross_track", 0)["none"]["n_scored"], t("cross_track", 0)["none"]["n_hit"]), (2, 1))
        self.assertEqual((t("all", 1)["none"]["n_scored"], t("all", 1)["none"]["n_hit"]), (2, 2))
        self.assertEqual(t("cross_track", 1)["none"]["n_scored"], 0)
        self.assertIsNone(t("cross_track", 1)["none"]["top1"])
        self.assertEqual(self.s["all"]["overall"]["top"]["none"],
                         {"n_scored": 7, "n_hit": 6, "n_all_pos_gated": 0, "n_some_pos_gated": 0, "top1": 6 / 7})

    def test_gated_out_positives_are_counted(self):
        # lag 1: only x2 (its one positive a3 is 20 m away, gate 4.33 m) loses all positives; a1's positives have unknown d (not gated)
        top = lambda sc, k, g: {c: self.s[sc]["per_lag"][k]["top"][g][c] for c in ("n_scored", "n_all_pos_gated", "n_some_pos_gated")}
        self.assertEqual(top("all", 0, "dist"), {"n_scored": 5, "n_all_pos_gated": 1, "n_some_pos_gated": 0})
        self.assertEqual(top("cross_track", 0, "dist"), {"n_scored": 2, "n_all_pos_gated": 1, "n_some_pos_gated": 0})
        self.assertEqual(top("all", 0, "none"), {"n_scored": 5, "n_all_pos_gated": 0, "n_some_pos_gated": 0})   # no gate: nothing gated
        self.assertEqual(self.s["all"]["overall"]["top"]["dist"]["n_all_pos_gated"], 1)

    def test_t_step_keeps_only_multiples(self):
        s = scan(t_step=3)["scopes"]["all"]["per_lag"]          # only T = 3: lag 1 (frame 2) and lag 2 (frame 1)
        self.assertEqual([(r["n_pos"], r["n_neg"]) for r in s], [(3, 3), (2, 2), (0, 0)])


class GateTest(unittest.TestCase):
    """Only T = 10 is used (t_step 10); the positive is 5 m from both queries; allowed = 3 + 40 * k / 30 m."""

    def test_the_radius_grows_with_the_lag(self):
        spec = {"q9": (2, 9, "1", E0, (0, 0)), "q8": (3, 8, "1", E0, (0, 0)), "g": (1, 10, "1", E0, (5, 0))}
        s = scan(spec, n_lag=2, t_step=10)["scopes"]["all"]["per_lag"]
        self.assertEqual((s[0]["top"]["none"]["n_hit"], s[0]["top"]["dist"]["n_hit"], s[0]["top"]["dist"]["n_scored"]), (1, 0, 1))   # 4.33 m < 5
        self.assertEqual((s[1]["top"]["none"]["n_hit"], s[1]["top"]["dist"]["n_hit"], s[1]["top"]["dist"]["n_scored"]), (1, 1, 1))   # 5.67 m >= 5

    def test_some_positives_gated_out_is_not_a_miss_when_another_positive_wins(self):
        spec = {"q": (2, 9, "1", E0, (0, 0)), "g1": (1, 10, "1", E0, (1, 0)), "g2": (3, 10, "1", E0, (50, 0)), "n": (4, 10, "2", E1, (2, 0))}
        d = scan(spec, n_lag=1, t_step=10)["scopes"]["all"]["per_lag"][0]["top"]["dist"]
        self.assertEqual((d["n_scored"], d["n_hit"], d["n_all_pos_gated"], d["n_some_pos_gated"]), (1, 1, 0, 1))   # g2 gated, g1 stays

    def test_candidates_all_gated_is_a_miss(self):
        spec = {"q": (2, 9, "1", E0, (0, 0)), "g1": (1, 10, "1", E0, (50, 0)), "n": (4, 10, "2", E1, (60, 0))}
        d = scan(spec, n_lag=1, t_step=10)["scopes"]["all"]["per_lag"][0]["top"]
        self.assertEqual((d["none"]["n_scored"], d["none"]["n_hit"]), (1, 1))
        self.assertEqual((d["dist"]["n_scored"], d["dist"]["n_hit"], d["dist"]["n_all_pos_gated"]), (1, 0, 1))

    def test_ties_go_to_the_lowest_hypothesis_id(self):
        spec = {"q": (9, 9, "1", E0, None), "g_neg": (1, 10, "2", E0, None), "g_pos": (2, 10, "1", E0, None)}
        self.assertEqual(scan(spec, n_lag=1, t_step=10)["scopes"]["all"]["per_lag"][0]["top"]["none"]["n_hit"], 0)

    def test_fps_scales_the_radius(self):
        spec = {"q9": (2, 9, "1", E0, (0, 0)), "g": (1, 10, "1", E0, (5, 0))}
        slow = scan(spec, n_lag=1, t_step=10, fps=10.0)["scopes"]["all"]["per_lag"][0]["top"]["dist"]    # 3 + 40 / 10 = 7 m
        self.assertEqual(slow["n_hit"], 1)

    def test_bin_edges_are_inclusive_below_exclusive_above(self):
        spec = {"q": (2, 9, "1", E0, (0, 0)), "g1": (1, 10, "1", E0, (.999, 0)), "g2": (3, 10, "1", E0, (1.0, 0)),
                "g3": (4, 10, "1", E0, (4.999, 0)), "g4": (5, 10, "1", E0, (5.0, 0))}
        got = [(r["n_pos"], r["n_neg"]) for r in scan(spec, n_lag=1, t_step=10)["scopes"]["all"]["per_dbin"]]
        self.assertEqual(got, [(1, 0), (2, 0), (1, 0), (0, 0)])    # <1: .999 | 1-5: 1.0 and 4.999 | >=5: 5.0


class SpeedTest(unittest.TestCase):
    # hypothesis 1: frames 1, 2, (3 without position), 4 at x = 0, 1, -, 4 -> 1 m / 1 frame and 3 m / 2 frames = 30 and 45 m/s at 30 fps
    # hypothesis 2: frames 1, 2 at x = 0, 2 -> 60 m/s; hypothesis 3: one crop (no step). Median of 30, 45, 60 = 45.
    SPEED = {"a1": (1, 1, "1", E0, (0, 0)), "a2": (1, 2, "1", E0, (1, 0)), "a3": (1, 3, "1", E0, None), "a4": (1, 4, "1", E0, (4, 0)),
             "b1": (2, 1, "2", E1, (0, 5)), "b2": (2, 2, "2", E1, (0, 7)), "c1": (3, 1, "3", E2, (9, 9))}

    def test_median_own_track_speed(self):
        crops, _ = objects(self.SPEED)
        self.assertEqual(te.own_speed(crops, 30.0), {"median_speed_mps": 45.0, "speed_n": 3})
        self.assertEqual(te.own_speed(crops, 15.0)["median_speed_mps"], 22.5)                    # scales with fps
        self.assertEqual(te.own_speed(objects({"c1": self.SPEED["c1"]})[0], 30.0), {"median_speed_mps": None, "speed_n": 0})

    def run_one(self, gate_speed, extra):
        tmp = Path(tempfile.mkdtemp(prefix="probex_te_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        emb = write_video(tmp / "ts", "v1", spec_tracks(self.SPEED), [], with_images=False, extra=extra)
        write_templates(tmp / "ts", tmp / "t", "v1", emb)
        with contextlib.redirect_stderr(io.StringIO()) as err:
            res = te.run(tmp / "ts", tmp / "t", tmp / "out", max_lag=3, d_bins=EDGES, gate_speed=gate_speed, make_plots=False)
        return res, (tmp / "out" / "report.md").read_text(encoding="utf-8"), err.getvalue(), json.loads((tmp / "out" / "metrics.json").read_text())

    def test_report_gives_speed_fps_source_and_warns_when_the_gate_is_tighter(self):
        res, rep, err, js = self.run_one(40.0, {"crop_params": {"effective_fps": 30.0}})
        v = js["videos"][0]
        self.assertEqual((v["median_speed_mps"], v["fps"], v["fps_source"], v["speed_warning"]), (45.0, 30.0, "meta effective_fps", True))
        self.assertIn("| v1 | validation | 30 | meta effective_fps | 45.0 | 3 |", rep)
        self.assertIn("WARNING v1: median own-track speed 45.0 m/s is above the gate speed 40.0 m/s: the gate is tighter than the vehicles "
                      "move; check the video fps.", rep)
        self.assertIn("[temporal] WARNING v1", err)
        self.assertIn("Distance gate (diagnostic, not the headline)", rep)

    def test_no_warning_below_the_gate_speed_and_default_fps_is_named(self):
        res, rep, err, js = self.run_one(50.0, None)
        v = js["videos"][0]
        self.assertEqual((v["fps"], v["speed_warning"]), (30.0, False))
        self.assertIn("default 30", v["fps_source"])
        self.assertNotIn("WARNING", rep)
        self.assertNotIn("WARNING", err)


class OwnTrackTest(unittest.TestCase):
    def test_own_track_removed_in_cross_track_only(self):
        spec = {"q": (1, 9, "1", E0, (0, 0)), "g_own": (1, 10, "1", E0, (0, 0)), "g_other": (2, 10, "1", X, (0, 0))}
        s = scan(spec, n_lag=1, t_step=10)["scopes"]
        self.assertEqual(s["all"]["per_lag"][0]["n_pos"], 2)
        self.assertEqual(s["cross_track"]["per_lag"][0]["n_pos"], 1)
        # all: the own crop (1.0) is top-1; cross_track: only g_other (.6) is left and is a positive
        self.assertEqual(s["cross_track"]["per_lag"][0]["top"]["none"]["n_hit"], 1)


class HeatmapMaskTest(unittest.TestCase):
    def test_cells_with_few_positives_or_negatives_are_masked(self):
        cell = lambda p, n, a: {"n_pos": p, "n_neg": n, "auc": a}
        grid = te.masked_auc_grid([[cell(20, 20, .9), cell(19, 50, .8)], [cell(50, 19, .7), cell(0, 30, None)]])
        self.assertEqual(grid[0, 0], .9)                            # 20 is enough
        self.assertTrue(np.isnan(grid[0, 1]) and np.isnan(grid[1, 0]) and np.isnan(grid[1, 1]))


def spec_tracks(spec):
    tracks = {}
    for name, (hypo, frame, ident, e, pos) in spec.items():
        c, em = crop(hypo, frame, ident, e, pos=pos, dist=10.0 if pos else None)
        c["crop_file"] = f"crops/{name}.jpg"
        tracks.setdefault(str(hypo), (hypo, []))[1].append((c, em))
    return tracks


class RunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="probex_te_"))
        cls.data, cls.tdir = cls.tmp / "ts", cls.tmp / "t"
        for vid, split in (("v1", "validation"), ("v2", "test")):
            emb = write_video(cls.data, vid, spec_tracks(SPEC), [], with_images=False)
            # write_video keys embeddings by "<vid>/<crop_file>"
            write_templates(cls.data, cls.tdir, vid, emb, split=split)
        cls.out = cls.tmp / "out"
        with contextlib.redirect_stderr(io.StringIO()) as err:
            cls.res = te.run(cls.data, cls.tdir, cls.out, max_lag=3, d_bins=EDGES)
        cls.err = err.getvalue()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_totals_per_set_and_total(self):
        for name, mult in (("validation", 1), ("test", 1)):
            self.assertEqual(self.res["sets"][name]["scopes"]["all"]["overall"]["n_pos"], 8 * mult)
        tot = self.res["total"]["scopes"]["all"]
        self.assertEqual((tot["overall"]["n_pos"], tot["per_lag"][0]["n_pos"], tot["per_lag"][0]["n_neg"]), (16, 12, 12))
        self.assertEqual(self.res["per_set_videos"], {"test": 1, "validation": 1})
        self.assertEqual(self.res["total"]["own_track_pairs"], {"pos": 12, "neg": 0})

    def test_outputs(self):
        for f in ("report.md", "per_lag.csv", "per_dbin.csv", "per_cell.csv", "per_video.csv", "per_set.csv", "metrics.json",
                  "config.yaml", "plots/auc_vs_lag.png", "plots/top1_vs_lag.png", "plots/positive_rate_vs_d.png",
                  "plots/heatmap_auc_lag_x_d.png", "plots/score_distributions.png", "plots/per_video/v1.png",
                  "plots/per_video/v2.png"):
            self.assertTrue((self.out / f).is_file(), f)
        rows = csv_rows(self.out / "per_lag.csv")
        self.assertEqual({r["set"] for r in rows}, {"total", "validation", "test"})
        self.assertEqual(len(rows), 3 * 2 * 3)                                       # sets x scopes x lags
        self.assertEqual(len(csv_rows(self.out / "per_cell.csv")), 3 * 2 * 3 * 4)
        self.assertEqual([r["video_id"] for r in csv_rows(self.out / "per_video.csv")], ["v1", "v1", "v2", "v2"])
        self.assertEqual(json.loads((self.out / "metrics.json").read_text())["total"]["scopes"]["all"]["overall"]["n_pos"], 16)
        self.assertEqual(self.out.joinpath("plots/auc_vs_lag.png").read_bytes()[:4], b"\x89PNG")

    def test_report_lag_table_and_definitions(self):
        r = (self.out / "report.md").read_text(encoding="utf-8")
        self.assertIn("## Scope cross_track: by lag", r)
        self.assertIn("| 1 | 12 | 12 | 50.00% | 0.8889 |", r)
        self.assertIn("| 1 | 4 | 12 | 25.00% | 0.6667 | n/a | 50.0% (n=4) | 50.0% (n=4) |", r)
        self.assertIn("resolution 0.001", r)
        self.assertIn("| 1 | 10 | 80.0% | 80.0% | 2 (20.0%) | 0 (0.0%) |", r)                 # gate diagnostic: x2 of each video loses its positive
        self.assertIn("## Totals per split set", r)
        self.assertIn("lower edge inclusive, upper exclusive", r)

    def test_time_per_video_is_printed(self):
        self.assertRegex(self.err, r"\[temporal\] v1 \(validation\): 8 crops, 2 frames T, 16 labelled pairs, [0-9.]+ s")

    def test_no_plots_and_refusal_of_an_existing_out(self):
        with self.assertRaises(SystemExit):
            te.run(self.data, self.tdir, self.out)
        with contextlib.redirect_stderr(io.StringIO()):
            te.run(self.data, self.tdir, self.tmp / "o2", max_lag=2, make_plots=False)
        self.assertFalse((self.tmp / "o2" / "plots").exists())
        self.assertTrue((self.tmp / "o2" / "report.md").is_file())

    def test_headline(self):
        self.assertEqual(te.headline(self.res),
                         "cross_track auc_lag1=0.6667 top1_lag1=50.0% (n=4) auc_lag3=n/a top1_lag3=n/a "
                         "(gated top-1, diagnostic: lag1 50.0% (n=4), lag3 n/a)")

    def test_video_without_template_is_listed(self):
        emb = write_video(self.data, "v3", spec_tracks(SPEC), [], with_images=False)
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                res = te.run(self.data, self.tdir, self.tmp / "o3", max_lag=3, make_plots=False)
            self.assertEqual(res["videos_skipped"], ["v3"])
        finally:
            shutil.rmtree(self.data / "videos" / "v3")


# ---------------------------------------------------------------- problems-only mode
# Video v1 (max lag 3, d-bin edges (1, 5), fps 30, gate 3 m + 40 m/s * k / fps = 4.33 m at lag 1). Embeddings E0, E1, E2, X [.6,.8,0],
# Y [.8,.6,0], Z [.6,0,.8]. Crops (hypo, frame, identity, embedding, position):
#   frame 3: a3 (1,"1",E0,(0,0))  b3 (2,"2",E1,(4,0))  z3 (9,"3",Z,(20,0))        frame 4: a4 (as a3)  b4 (as b3)
#   frame 5 = T of the swap P1 (hypo_ids 1, 2): a5 (1,"2",E0,(0,0))  b5 (2,"1",E1,(4,0))  z5 (9,"3",Z,(20,0))   (h1 and h2 swapped)
#   frame 6: c6 (3,"7",X,(30,0))   frame 7: c7 (3,"7",X,(30,0))  z7 (9,"3",Z,(20,0))
#   frame 8 = T of the switch P2 (hypo_ids 3, 4): d8 (4,"7",Y,(30.5,0)) (h2 of the switch: exists only at T)  w8 (5,"8",E1,(40,0))  z8 (9,"3",Z,(20,0))
# Also in meta.json, never used: a miss_cov problem with a frame and a switch without frame.
# Involved queries. P1: frame 4 (lag 1) a4 b4, frame 3 (lag 2) a3 b3 (z3 and h9 are not involved); gallery a5 b5 z5.
#   a4 (id 1): a5 neg 1.0 d0 own | b5 pos 0 d4 | z5 neg .6 d20.   b4 (id 2): a5 pos 0 d4 | b5 neg 1.0 d0 own | z5 neg 0 d16.  (a3, b3 equal)
#   scope all, lag 1: 2 pos 4 neg, AUC = (pos 0 beats nothing, ties one 0 of the four negatives: .5 each) = 1/8, top-1 0 of 2 (the own crop wins).
#   a4 all: ranks a5 1.0, z5 .6, b5 0 -> rank of the positive 3; b4 all: b5 1.0, then a5 and z5 tie at 0, a5 (hypothesis 1) first -> rank 2.
#   scope cross_track (own removed), lag 1: 2 pos (0, 0) 2 neg (.6, 0) -> AUC 1/4; a4: z5 .6 wins (miss, rank 2); b4: a5 and z5 tie at 0,
#   the lowest hypothesis id (a5, the positive) wins (hit, rank 1). Gate 4.33 m: z5 is gated out of both, so both hit.
#   P2: c7 (lag 1) and c6 (lag 2), id 7, X; gallery d8 w8 z8: d8 pos .96 d.5 | w8 neg .8 d10 | z8 neg .36 d10 -> hit, rank 1, AUC 1.
#   h4 has no crop before T: no query of its own.
# All queries. P1: lag 1 a4 b4, lag 2 a3 b3 z3 (z3 id 3: z5 is its positive but is its own track). P2: lag 1 c7 z7, lag 2 c6, lag 3 a5 b5 z5.

SPEC_P = {"a3": (1, 3, "1", E0, (0, 0)), "b3": (2, 3, "2", E1, (4, 0)), "z3": (9, 3, "3", [.6, 0, .8], (20, 0)),
          "a4": (1, 4, "1", E0, (0, 0)), "b4": (2, 4, "2", E1, (4, 0)),
          "a5": (1, 5, "2", E0, (0, 0)), "b5": (2, 5, "1", E1, (4, 0)), "z5": (9, 5, "3", [.6, 0, .8], (20, 0)),
          "c6": (3, 6, "7", X, (30, 0)), "c7": (3, 7, "7", X, (30, 0)), "z7": (9, 7, "3", [.6, 0, .8], (20, 0)),
          "d8": (4, 8, "7", [.8, .6, 0], (30.5, 0)), "w8": (5, 8, "8", E1, (40, 0)), "z8": (9, 8, "3", [.6, 0, .8], (20, 0))}
PROBLEMS_P = [
    {"problem_id": "p1", "type": "swap", "frame": 5, "hypo_ids": [1, 2], "gt_ids": [1, 2], "note": None},
    {"problem_id": "p2", "type": "switch", "frame": 8, "hypo_ids": [3, 4], "gt_ids": [7], "note": None},
    {"problem_id": "p3", "type": "miss_cov", "frame": 5, "hypo_ids": [], "gt_ids": [1], "note": None},
    {"problem_id": "p4", "type": "switch", "frame": None, "hypo_ids": [3, 11], "gt_ids": [7], "note": "no box"}]


class ProblemsOnlyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="probex_te_"))
        cls.data, cls.tdir = cls.tmp / "ts", cls.tmp / "t"
        emb = write_video(cls.data, "v1", spec_tracks(SPEC_P), PROBLEMS_P, with_images=False)
        write_templates(cls.data, cls.tdir, "v1", emb, split="validation")
        emb = write_video(cls.data, "v2", spec_tracks(SPEC), [PROBLEMS_P[2], PROBLEMS_P[3]], with_images=False)   # nothing usable
        write_templates(cls.data, cls.tdir, "v2", emb, split="test")
        cls.runs = {}
        for q in ("involved", "all"):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                cls.runs[q] = te.run(cls.data, cls.tdir, cls.tmp / q, max_lag=3, d_bins=EDGES, problems_only=True, queries=q, t_step=7, sheets=False)
            cls.runs[q + "_err"] = err.getvalue()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def lag(self, q, typ, sc, k):
        t = self.runs[q]["total"] if typ == "both" else self.runs[q]["by_type"][typ]["total"]
        return t["scopes"][sc]["per_lag"][k - 1]

    def counts(self, q, typ, sc):
        return [(r["n_queries"], r["top"]["none"]["n_scored"], r["top"]["none"]["n_hit"], r["n_pos"], r["n_neg"])
                for r in (self.lag(q, typ, sc, k) for k in (1, 2, 3))]

    def test_T_set_and_blocks(self):
        r = self.runs["involved"]
        # T = 5 (swap) and 8 (switch); the miss_cov at 5 and the switch without frame are not used; --t-step 7 is ignored
        self.assertEqual([(p["problem_id"], p["frame"], p["n_queries"]) for p in r["problem_status"]], [("p1", 5, 4), ("p2", 8, 2)])
        self.assertEqual((r["total"]["n_frames"], r["by_type"]["swap"]["total"]["n_frames"]), (2, 1))
        self.assertEqual(r["videos"][0]["n_problems"], 2)
        self.assertIsNone(yaml_cfg(self.tmp / "involved")["t_step"])

    def test_video_without_problems_is_skipped_and_listed(self):
        r = self.runs["involved"]
        self.assertEqual((r["videos_evaluated"], r["videos_no_problems"], r["videos_skipped"]), (["v1"], ["v2"], []))
        rep = (self.tmp / "involved" / "report.md").read_text(encoding="utf-8")
        self.assertIn("no swap or switch problem with a frame, skipped: 1 (v2)", rep)
        self.assertIn("`--t-step` is ignored", rep)
        self.assertNotIn("v2", self.runs["involved_err"])

    def test_involved_queries_lags_and_scopes(self):
        # (n queries, scored, hits, pos, neg) for lags 1, 2, 3
        self.assertEqual(self.counts("involved", "swap", "all"), [(2, 2, 0, 2, 4), (2, 2, 0, 2, 4), (0, 0, 0, 0, 0)])
        self.assertEqual(self.counts("involved", "swap", "cross_track"), [(2, 2, 1, 2, 2), (2, 2, 1, 2, 2), (0, 0, 0, 0, 0)])
        self.assertEqual(self.counts("involved", "switch", "all"), [(1, 1, 1, 1, 2), (1, 1, 1, 1, 2), (0, 0, 0, 0, 0)])   # h4 has no history
        self.assertEqual(self.counts("involved", "switch", "cross_track"), self.counts("involved", "switch", "all"))
        self.assertEqual(self.counts("involved", "both", "cross_track"), [(3, 3, 2, 3, 4), (3, 3, 2, 3, 4), (0, 0, 0, 0, 0)])
        self.assertAlmostEqual(self.lag("involved", "swap", "all", 1)["auc"], 1 / 8, places=3)
        self.assertAlmostEqual(self.lag("involved", "swap", "cross_track", 1)["auc"], 1 / 4, places=3)
        self.assertAlmostEqual(self.lag("involved", "switch", "all", 1)["auc"], 1.0, places=3)
        self.assertAlmostEqual(self.lag("involved", "both", "cross_track", 1)["auc"], 5 / 12, places=3)
        self.assertEqual(self.lag("involved", "swap", "all", 1)["own_neg"], 2)                  # a4-a5 and b4-b5
        self.assertEqual(self.lag("involved", "switch", "all", 1)["own_neg"], 0)
        g = self.lag("involved", "swap", "cross_track", 1)["top"]["dist"]                      # z5 (d 20 m, 16 m) is gated out: both hit
        self.assertEqual((g["n_scored"], g["n_hit"]), (2, 2))

    def test_d_bins_per_type(self):
        per = lambda typ, sc: [(r["n_pos"], r["n_neg"]) for r in self.runs["involved"]["by_type"][typ]["total"]["scopes"][sc]["per_dbin"]]
        # swap, scope all, lags 1 and 2: "<1" the own pairs (neg), "1-5" the positives (d 4), ">=5" z5 (d 20, 16)
        self.assertEqual(per("swap", "all"), [(0, 4), (4, 0), (0, 4), (0, 0)])
        self.assertEqual(per("swap", "cross_track"), [(0, 0), (4, 0), (0, 4), (0, 0)])
        self.assertEqual(per("switch", "all"), [(2, 0), (0, 0), (0, 4), (0, 0)])               # pos d .5; w8 and z8 are 10 m away

    def test_all_queries(self):
        # swap: lag 1 a4 b4; lag 2 a3 b3 z3 (z3's positive z5 is its own track: scored only in scope all)
        self.assertEqual([r["n_queries"] for r in (self.lag("all", "swap", "all", k) for k in (1, 2, 3))], [2, 3, 0])
        self.assertEqual([self.lag("all", "swap", "all", k)["top"]["none"]["n_scored"] for k in (1, 2, 3)], [2, 3, 0])
        self.assertEqual([self.lag("all", "swap", "cross_track", k)["top"]["none"]["n_scored"] for k in (1, 2, 3)], [2, 2, 0])
        # switch: lag 1 c7 z7; lag 2 c6; lag 3 a5 b5 z5 (only z5 has a positive, its own track)
        self.assertEqual([r["n_queries"] for r in (self.lag("all", "switch", "all", k) for k in (1, 2, 3))], [2, 1, 3])
        self.assertEqual([self.lag("all", "switch", "all", k)["top"]["none"]["n_scored"] for k in (1, 2, 3)], [2, 1, 1])
        self.assertEqual([self.lag("all", "switch", "cross_track", k)["top"]["none"]["n_scored"] for k in (1, 2, 3)], [1, 1, 0])
        self.assertEqual([r["n_queries"] for r in (self.lag("all", "both", "all", k) for k in (1, 2, 3))], [4, 4, 3])
        self.assertEqual(self.runs["all"]["problem_status"][1]["n_queries"], 6)

    def test_per_problem_lag_rows_by_hand(self):
        rows = csv_rows(self.tmp / "involved" / "per_problem_lag.csv")
        self.assertEqual(len(rows), 6)
        self.assertEqual([(r["video"], r["set"], r["problem_id"], r["type"], r["T"]) for r in rows[:1]], [("v1", "validation", "p1", "swap", "5")])
        by = {(r["problem_id"], r["hypo_id"], r["lag"]): r for r in rows}
        f = lambda x: None if x == "" else float(x)
        want = {  # (problem, hypo, lag): scope -> (n gallery, has positive, top-1, rank, d, cos pos, cos neg)
            ("p1", "1", "1"): {"all": (3, 1, 0, 3, 4, 0, 1.0), "cross_track": (2, 1, 0, 2, 4, 0, .6)},       # a4
            ("p1", "2", "1"): {"all": (3, 1, 0, 2, 4, 0, 1.0), "cross_track": (2, 1, 1, 1, 4, 0, 0)},        # b4
            ("p2", "3", "1"): {"all": (3, 1, 1, 1, .5, .96, .8), "cross_track": (3, 1, 1, 1, .5, .96, .8)}}   # c7
        for key, scopes in want.items():
            for sc, vals in scopes.items():
                got = [f(by[key][f"{c}_{sc}"]) for c in ("n_gallery", "has_positive", "top1", "rank_best_pos", "d_best_pos", "cos_best_pos", "cos_best_neg")]
                for g, w in zip(got, vals):
                    self.assertAlmostEqual(g, w, places=4, msg=(key, sc, got))
        self.assertEqual({(r["problem_id"], r["hypo_id"]) for r in rows}, {("p1", "1"), ("p1", "2"), ("p2", "3")})   # no row for h4
        self.assertEqual(sorted(r["lag"] for r in rows if r["problem_id"] == "p2"), ["1", "2"])

    def test_outputs_per_type_tables_and_plots(self):
        out = self.tmp / "involved"
        for f in ("report.md", "per_problem_lag.csv", "per_lag.csv", "per_dbin.csv", "per_cell.csv", "per_set.csv", "per_video.csv",
                  "metrics.json", "config.yaml", "plots/auc_vs_lag.png", "plots/top1_vs_lag.png", "plots/per_video/v1.png"):
            self.assertTrue((out / f).is_file(), f)
        self.assertFalse((out / "plots" / "per_video" / "v2.png").exists())
        lag = csv_rows(out / "per_lag.csv")
        self.assertEqual({r["type"] for r in lag}, {"swap", "switch", "both"})
        self.assertEqual(len(lag), 2 * 3 * 2 * 3)                                         # sets (total, validation) x types x scopes x lags
        r = [r for r in lag if (r["set"], r["type"], r["scope"], r["lag"]) == ("total", "swap", "cross_track", "1")][0]
        self.assertEqual((r["n_pos"], r["n_neg"], r["n_queries"], r["top1_none"], r["n_scored_none"]), ("2", "2", "2", "0.5", "2"))
        self.assertEqual(len(csv_rows(out / "per_cell.csv")), 2 * 3 * 2 * 3 * 4)
        self.assertEqual(len(csv_rows(out / "per_dbin.csv")), 2 * 3 * 2 * 4)
        self.assertEqual({r["type"] for r in csv_rows(out / "per_video.csv")}, {"swap", "switch", "both"})
        rep = (out / "report.md").read_text(encoding="utf-8")
        self.assertIn("## Problems: lag table", rep)
        self.assertIn("### swap: 1 problems, 1 with at least one query, 4 queries in total", rep)
        self.assertIn("| cross_track | 1 | 2 | 2 | 2 | 2 | 50.00% | 0.2500* | 50.0% (n=2) | 100.0% (n=2) |", rep)
        self.assertIn("### switch: 1 problems, 1 with at least one query, 2 queries in total", rep)
        self.assertIn("### Problems without a query (0)", rep)
        self.assertEqual((out / "plots" / "auc_vs_lag.png").read_bytes()[:4], b"\x89PNG")

    def test_all_queries_score_a_shared_T_once_and_count_it_for_each_type(self):
        # p1 (swap) and p5 (switch) both at T = 5; queries all: lag 1 a4 b4, lag 2 a3 b3 z3 (the same block, whatever the problems)
        probs = PROBLEMS_P[:1] + [{"problem_id": "p5", "type": "switch", "frame": 5, "hypo_ids": [2], "gt_ids": [1], "note": None}]
        crops, emb = objects(SPEC_P)
        lv, rows, st = te.scan_problems(crops, emb, probs, 30.0, 3, EDGES, 3.0, 40.0, queries="all")
        pos = lambda t: [int(lv[t].hist[("all", "pos")].reshape(3, -1, te.HIST_BINS)[k].sum()) for k in range(3)]
        self.assertEqual(pos("both"), [2, 3, 0])                                  # once: a4->b5, b4->a5; lag 2 adds z3->z5
        self.assertEqual((pos("swap"), pos("switch")), ([2, 3, 0], [2, 3, 0]))    # a T shared by two types counts for each
        self.assertEqual((lv["both"].nq.tolist(), lv["swap"].nq.tolist(), lv["switch"].nq.tolist()), ([2, 3, 0],) * 3)
        self.assertEqual((lv["both"].n_frames, lv["swap"].n_frames, lv["switch"].n_frames), (1, 1, 1))
        self.assertEqual([x["n_queries"] for x in st], [5, 5])                    # both problems report the block of their T
        self.assertEqual(len(rows), 5)                                            # one row per query, not per problem
        self.assertEqual({(r["problem_id"], r["type"], r["T"]) for r in rows}, {("p1;p5", "swap;switch", 5)})
        # involved: p5 only has h2 (b4, b3) and is its own block: b4 and b3 are counted once per problem
        lv2, rows2, _ = te.scan_problems(crops, emb, probs, 30.0, 3, EDGES, 3.0, 40.0, queries="involved")
        self.assertEqual((lv2["both"].nq.tolist(), lv2["swap"].nq.tolist(), lv2["switch"].nq.tolist()), ([3, 3, 0], [2, 2, 0], [1, 1, 0]))
        self.assertEqual((lv2["both"].n_frames, len(rows2)), (2, 6))

    def test_all_mode_by_type_in_a_run(self):
        data, tdir = self.tmp / "ts_same_T", self.tmp / "t_same_T"
        probs = PROBLEMS_P[:1] + [{"problem_id": "p5", "type": "switch", "frame": 5, "hypo_ids": [2], "gt_ids": [1], "note": None}]
        emb = write_video(data, "v1", spec_tracks(SPEC_P), probs, with_images=False)
        write_templates(data, tdir, "v1", emb)
        with contextlib.redirect_stderr(io.StringIO()):
            r = te.run(data, tdir, self.tmp / "o_same_T", max_lag=3, d_bins=EDGES, problems_only=True, queries="all", make_plots=False, sheets=False)
        q = lambda t: [x["n_queries"] for x in (r["total"] if t == "both" else r["by_type"][t]["total"])["scopes"]["all"]["per_lag"]]
        self.assertEqual((q("both"), q("swap"), q("switch")), ([2, 3, 0],) * 3)
        rep = (self.tmp / "o_same_T" / "report.md").read_text(encoding="utf-8")
        self.assertIn("### both: 2 problems, 2 with at least one query, 5 queries in total", rep)
        self.assertIn("each distinct T is scored once", rep)
        self.assertEqual(csv_rows(self.tmp / "o_same_T" / "per_problem_lag.csv")[0]["problem_id"], "p1;p5")

    def test_hypo_ids_are_compared_as_ints(self):
        crops, emb = objects(SPEC_P)
        as_str = [{**PROBLEMS_P[0], "hypo_ids": ["1", "2"]}, {**PROBLEMS_P[1], "hypo_ids": ["3", "4"]}]
        a = te.scan_problems(crops, emb, as_str, 30.0, 3, EDGES, 3.0, 40.0)
        b = te.scan_problems(crops, emb, PROBLEMS_P[:2], 30.0, 3, EDGES, 3.0, 40.0)
        self.assertEqual([x["n_queries"] for x in a[2]], [4, 2])
        self.assertEqual(a[0]["both"].nq.tolist(), b[0]["both"].nq.tolist())
        self.assertEqual(a[2][0]["hypo_ids"], [1, 2])

    def test_lag_masking_rules_of_the_curves(self):
        per = [{"n_pos": p, "n_neg": n, "top": {"none": {"n_scored": sc}}} for p, n, sc in
               ((20, 20, 5), (19, 50, 4), (50, 19, 6), (100, 100, 0), (0, 0, 0))]
        self.assertEqual(te.few_lags(per, "auc"), [False, True, True, False, True])     # < 20 positives or negatives
        self.assertEqual(te.few_lags(per, "top1"), [False, True, False, True, True])    # < 5 scored queries

    def test_queries_option_needs_problems_only(self):
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            te.main(["--dataset", "d", "--templates", "t", "--out", "o", "--queries", "all"])
        self.assertIn("--queries needs --problems-only", err.getvalue())

    def test_headline_names_swap_and_switch(self):
        h = te.headline(self.runs["involved"])
        self.assertTrue(h.startswith("swap cross_track auc_lag1=0.2500 top1_lag1=50.0% (n=2) auc_lag3=n/a"), h)
        self.assertIn("; switch cross_track auc_lag1=1.0000 top1_lag1=100.0% (n=1)", h)

    def test_problems_at_the_same_frame_keep_their_own_queries(self):
        probs = PROBLEMS_P[:1] + [{"problem_id": "p5", "type": "swap", "frame": 5, "hypo_ids": [2], "gt_ids": [1], "note": None}]
        crops, emb = objects(SPEC_P)
        lv, rows, st = te.scan_problems(crops, emb, probs, 30.0, 3, EDGES, 3.0, 40.0)
        self.assertEqual([x["n_queries"] for x in st], [4, 2])                    # b4 and b3 are involved in both problems
        self.assertEqual(lv["swap"].nq.tolist(), [3, 3, 0])                      # counted once per problem
        self.assertEqual(sorted((r["problem_id"], r["hypo_id"]) for r in rows if r["lag"] == 1), [("p1", 1), ("p1", 2), ("p5", 2)])

    def test_problem_without_gallery_or_queries_is_listed_with_a_reason(self):
        probs = [{"problem_id": "n1", "type": "swap", "frame": 99, "hypo_ids": [1], "gt_ids": [], "note": None},
                 {"problem_id": "n2", "type": "switch", "frame": 5, "hypo_ids": [4], "gt_ids": [], "note": None}]
        crops, emb = objects(SPEC_P)
        _, rows, st = te.scan_problems(crops, emb, probs, 30.0, 3, EDGES, 3.0, 40.0)
        self.assertEqual(rows, [])
        self.assertEqual([(x["problem_id"], x["n_queries"], x["reason"]) for x in st],
                         [("n1", 0, "no crop at T"), ("n2", 0, "no crop of the involved hypotheses at T-k")])


def yaml_cfg(path):
    import yaml
    return yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- sheets (lag_sheets.py)

class SheetsTest(unittest.TestCase):
    """The video of ProblemsOnlyTest (SPEC_P, PROBLEMS_P) with crop images. Sheet of p1 (swap, T = 5, gallery a5 (h1, GT 2), b5 (h2, GT 1),
    z5 (h9, GT 3) = columns in this order): row a4 (h1, GT 1) has cosines 1.0 (own, negative), 0 (positive), .6 (negative): top-1 of
    scope all = column 0, top-1 of cross_track = column 2 (negative: bold red), ranks all 3, cross 2, d 4.0 m. Row b4 (h2, GT 2): 0 (positive),
    1.0 (own, negative), 0 (negative): top-1 all = column 1, cross_track = column 0 (a tie at 0: the first column; a positive), ranks all 2,
    cross 1. p2 (switch, T = 8, gallery d8 (h4), w8 (h5), z8 (h9)): h3 has rows c6 (lag 2), c7 (lag 1); h4 appears at T: no row."""

    @classmethod
    def setUpClass(cls):
        from problem_extractor import lag_sheets as ls
        cls.ls = ls
        cls.tmp = Path(tempfile.mkdtemp(prefix="probex_ls_"))
        cls.data, cls.tdir = cls.tmp / "ts", cls.tmp / "t"
        emb = write_video(cls.data, "v1", spec_tracks(SPEC_P), PROBLEMS_P, with_images=True)
        write_templates(cls.data, cls.tdir, "v1", emb)
        cls.vdir, cls.adir = cls.tmp / "videos", cls.tmp / "ann"
        cls.vdir.mkdir()
        cls.adir.mkdir()
        cls.video = cls.vdir / "v1.mp4"
        wr = cv2.VideoWriter(str(cls.video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
        for i in range(10):
            wr.write(np.full((240, 320, 3), 20 * i, np.uint8))
        wr.release()
        (cls.adir / "v1.xml").write_text('<annotations><track id="7" label="car"><box frame="5" outside="0" occluded="0" xtl="100" '
                                         'ytl="100" xbr="150" ybr="160"/></track></annotations>', encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_te(self, name, **kw):
        with contextlib.redirect_stderr(io.StringIO()):
            return te.run(self.data, self.tdir, self.tmp / name, max_lag=3, d_bins=EDGES, problems_only=True, make_plots=False, **kw)

    def report(self, name):
        return (self.tmp / name / "report.md").read_text(encoding="utf-8")

    def test_no_sheets_line_when_off_not_problems_only_or_failing(self):
        res = self.run_te("ns1", sheets=False)
        self.assertEqual(te.no_sheets_line(res["sheets"]), "no sheets written, reason: `--no-sheets`")
        self.assertIn("no sheets written, reason: `--no-sheets`", self.report("ns1"))
        with contextlib.redirect_stderr(io.StringIO()):
            res = te.run(self.data, self.tdir, self.tmp / "ns2", max_lag=3, d_bins=EDGES, make_plots=False, t_step=1)
        self.assertIn("no sheets written, reason: sheets exist only with `--problems-only`", self.report("ns2"))
        self.assertFalse(res["sheets"]["enabled"])
        with mock.patch.object(self.ls, "write_video_sheets", side_effect=OSError("read-only")):
            res = self.run_te("ns3")
        self.assertIn("no sheets written, reason: write errors (v1: read-only)", self.report("ns3"))
        self.assertTrue((self.tmp / "ns3" / "per_problem_lag.csv").exists())
        res = self.run_te("ns4")                                                                        # sheets written: no such line
        self.assertEqual(res["sheets"]["n"], 2)
        self.assertNotIn("no sheets written", self.report("ns4"))

    def test_all_problems_skipped_is_not_reported_as_no_problem(self):
        with mock.patch.object(self.ls, "write_video_sheets", return_value={"n": 0, "dropped": 0, "note": "", "entries": []}):
            res = self.run_te("ns7")
        self.assertIn("no sheets written, reason: 2 problems with an event frame, all skipped: no query crop at T-1..T-3 of an involved hypothesis, "
                      "or no crop at T", self.report("ns7"))
        self.assertEqual(res["sheets"]["n_problems"], 2)

    def test_stdout_line(self):
        argv = ["--dataset", str(self.data), "--templates", str(self.tdir), "--max-lag", "3", "--no-plots", "--problems-only", "--no-sheets"]
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            te.main(argv + ["--out", str(self.tmp / "ns5")])
        self.assertIn("no sheets written, reason: `--no-sheets`", out.getvalue())

    def layout(self, pid, queries="involved", n=6):
        crops, emb = objects(SPEC_P)
        probs = [p for p in PROBLEMS_P if p["problem_id"] == pid]
        lv, rows, st = te.scan_problems(crops, emb, probs, 30.0, 3, EDGES, 3.0, 40.0, queries)
        keyed = {(r["T"], r["query_crop_uid"]): r for r in rows}
        p = probs[0]
        by_h = {h: [c for c in crops.values() if c.hypo == h] for h in p["hypo_ids"]}
        gal = [c for c in crops.values() if c.frame == p["frame"]]
        return self.ls.sheet_layout(p, gal, by_h, emb, keyed, "v1", queries, "m", 3, n)

    def test_layout_of_the_swap(self):
        lay = self.layout("p1")
        self.assertEqual([(g["label"], g["involved"]) for g in lay["gallery"]],
                         [("h=1  GT=2", True), ("h=2  GT=1", True), ("h=9  GT=3", False)])             # columns sorted by hypothesis id
        self.assertEqual([b["hypo"] for b in lay["blocks"]], [1, 2])
        h1, h2 = lay["blocks"][0]["rows"], lay["blocks"][1]["rows"]
        self.assertEqual([r["lag"] for r in h1], [2, 1])                                                # earliest first, nearest to T last
        a4 = h1[1]
        self.assertEqual((a4["label"], a4["label2"]), ("h=1 GT=1", "lag 1 (frame 4)"))
        self.assertEqual([c["kind"] for c in a4["cells"]], ["neg", "pos", "neg"])
        self.assertEqual([c["own"] for c in a4["cells"]], [True, False, False])
        self.assertEqual([c["top1_all"] for c in a4["cells"]], [True, False, False])
        self.assertEqual([c["top1_cross"] for c in a4["cells"]], [False, False, True])
        self.assertEqual([c["bold_red"] for c in a4["cells"]], [False, False, True])                   # the cross_track top-1 is a negative
        for got, want in zip((c["cos"] for c in a4["cells"]), (1.0, 0.0, 0.6)):
            self.assertAlmostEqual(got, want, places=5)
        self.assertEqual((a4["rank"], a4["d"]), ({"all": 3, "cross_track": 2}, {"all": "4.0m", "cross_track": "4.0m"}))
        b4 = h2[1]
        self.assertEqual([c["kind"] for c in b4["cells"]], ["pos", "neg", "neg"])
        self.assertEqual([c["own"] for c in b4["cells"]], [False, True, False])
        self.assertEqual([c["top1_all"] for c in b4["cells"]], [False, True, False])
        self.assertEqual([(c["top1_cross"], c["bold_red"]) for c in b4["cells"]], [(True, False), (False, False), (False, False)])
        self.assertEqual(b4["rank"], {"all": 2, "cross_track": 1})

    def test_layout_of_the_switch_with_a_hypothesis_that_appears_at_T(self):
        lay = self.layout("p2")
        self.assertEqual([g["label"] for g in lay["gallery"]], ["h=4  GT=7", "h=5  GT=8", "h=9  GT=3"])
        h3, h4 = lay["blocks"]
        self.assertEqual([r["lag"] for r in h3["rows"]], [2, 1])
        self.assertEqual(h4["rows"], [])
        self.assertIn("no crop at lags 1..3; it appears at T", h4["title"])
        c7 = h3["rows"][1]
        self.assertEqual([c["kind"] for c in c7["cells"]], ["pos", "neg", "neg"])
        self.assertEqual([c["own"] for c in c7["cells"]], [False] * 3)                                  # h3 has no crop at T
        self.assertEqual([c["top1_cross"] for c in c7["cells"]], [True, False, False])
        self.assertEqual((c7["rank"], c7["d"]["all"]), ({"all": 1, "cross_track": 1}, "0.5m"))

    def test_pick_queries_keeps_the_earliest_and_the_nearest(self):
        cs = [Crop(f"u{f}", Path("x"), f, 1, None, (0, 0, 1, 1), None, None, None) for f in range(10, 30)]
        for n in (2, 6, 7):
            got = self.ls.pick_queries(cs, n)
            self.assertEqual((len(got), got[0].frame, got[-1].frame), (n, 10, 29))
            self.assertEqual([c.frame for c in got], sorted({c.frame for c in got}))
        self.assertEqual([c.frame for c in self.ls.pick_queries(cs, 1)], [29])
        self.assertEqual(len(self.ls.pick_queries(cs[:3], 6)), 3)
        self.assertEqual(self.ls.d_text({"has_positive_all": 1, "d_best_pos_all": None}, "all"), "?")
        self.assertEqual(self.ls.d_text({"has_positive_all": 0}, "all"), "-")

    def test_sheets_index_and_ranks_equal_the_csv(self):
        r = self.run_te("o_sheets")
        out = self.tmp / "o_sheets"
        for pid in ("p1", "p2"):
            img = cv2.imread(str(out / "sheets" / "v1" / f"{pid}.jpg"))
            self.assertIsNotNone(img)
            self.assertGreater(img.shape[0], 300)
        self.assertEqual(r["sheets"]["n"], 2)
        csv = csv_rows(out / "per_problem_lag.csv")
        md = (out / "sheets" / "v1" / "index.md").read_text(encoding="utf-8")
        for pid in ("p1", "p2"):
            best = lambda sc: min(int(x[f"rank_best_pos_{sc}"]) for x in csv if x["problem_id"] == pid and x[f"rank_best_pos_{sc}"])
            line = [l for l in md.splitlines() if l.startswith(f"| [{pid}]")][0]
            self.assertTrue(line.endswith(f"| {best('all')} | {best('cross_track')} | - |"), line)
        self.assertIn("| [p1](p1.jpg) | swap | 5 | [1, 2] | [1, 2] | 4 | 3 | 2 | 1 | - |", md)
        self.assertIn("| [p2](p2.jpg) | switch | 8 | [3, 4] | [7] | 2 | 3 | 1 | 1 | - |", md)
        rep = (out / "report.md").read_text(encoding="utf-8")
        self.assertIn("### Sheets", rep)
        self.assertIn("2 query x gallery sheets in `sheets/<video>/<problem_id>.jpg`", rep)
        self.assertIn("context panel: not requested", rep)                                              # no --videos-dir given

    def test_wider_gallery_gives_a_wider_sheet(self):
        def sheet(n_gallery):
            spec = {"q": (1, 4, "1", E0, (0, 0))}
            spec.update({f"g{i}": (10 + i, 5, "1", E0, (i, 0)) for i in range(n_gallery)})
            crops, emb = objects(spec)
            p = {"problem_id": "x", "type": "swap", "frame": 5, "hypo_ids": [1], "gt_ids": [1], "note": None}
            lay = self.ls.sheet_layout(p, [c for c in crops.values() if c.frame == 5], {1: [crops["v1/q"]]}, emb, {}, "v1", "involved", "m", 3)
            with contextlib.redirect_stderr(io.StringIO()):
                return self.ls.draw_sheet(lay, 0, self.ls._Tiles(lay["tile"]))
        a, b, c = sheet(3), sheet(8), sheet(14)
        self.assertEqual(a.shape[1], self.ls.MIN_WIDTH)                                                  # narrow galleries: the minimum width
        self.assertTrue(a.shape[1] < b.shape[1] < c.shape[1], (a.shape, b.shape, c.shape))

    def test_context_panel_boxes(self):
        c = lambda uid, h, box: Crop(uid, Path(uid), 5, h, None, box, None, None, None)
        frame = np.zeros((300, 400, 3), np.uint8)
        pan = self.ls.context_panel(frame, [c("a", 1, (10, 10, 50, 60)), c("b", 9, (200, 10, 50, 60))], [1], {5: [("7", (100, 100, 40, 40))]}, 5, 400)
        self.assertEqual(tuple(pan[40, 10]), self.ls.ORANGE)                                             # involved: orange, thick
        self.assertEqual(tuple(pan[40, 200]), (90, 90, 90))                                              # other hypothesis: grey, thin
        self.assertTrue(any(tuple(pan[100, x]) == self.ls.BLUE for x in range(100, 140)))                # annotation: dashed blue
        small = self.ls.context_panel(frame, [], [], {}, 5, 200)
        self.assertEqual(small.shape[:2], (150, 200))                                                    # downscaled to the width, never up

    @unittest.skipUnless(cv2.VideoWriter(str(Path(tempfile.gettempdir()) / "probex_probe.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (32, 32)).isOpened(),
                         "no mp4 writer")
    def test_frame_index_rule_and_the_context_panel_in_a_sheet(self):
        fr = self.ls.read_frames(self.video, [4, 2, 9, 40])                                              # 40 does not exist
        self.assertEqual(sorted(fr), [2, 4, 9])
        for i in (2, 4, 9):
            self.assertAlmostEqual(float(fr[i].mean()), 20 * i, delta=6)                                 # the n-th decoded frame is frame n
        r = self.run_te("o_ctx", videos_dir=self.vdir, annotation_dir=self.adir)
        self.assertEqual(r["sheets"]["videos"]["v1"], {"n": 2, "dropped": 0, "note": ""})
        # frame 5 exists: p1 gets the panel (taller than the sheet without), frame 8 as well
        self.run_te("o_plain")
        plain = cv2.imread(str(self.tmp / "o_plain" / "sheets" / "v1" / "p1.jpg"))
        withctx = cv2.imread(str(self.tmp / "o_ctx" / "sheets" / "v1" / "p1.jpg"))
        self.assertGreater(withctx.shape[0], plain.shape[0] + 200)

    def test_missing_video_or_annotation_writes_the_note(self):
        r = self.run_te("o_novideo", videos_dir=self.tmp / "no_such_videos", annotation_dir=self.adir)
        self.assertIn("no video file for v1", r["sheets"]["videos"]["v1"]["note"])
        self.assertEqual(r["sheets"]["videos"]["v1"]["n"], 2)                                           # the sheets are written anyway
        md = (self.tmp / "o_novideo" / "sheets" / "v1" / "index.md").read_text(encoding="utf-8")
        self.assertIn("Note: context panel skipped: no video file for v1", md)
        self.assertIn("- v1: 2 sheets; context panel skipped: no video file", (self.tmp / "o_novideo" / "report.md").read_text(encoding="utf-8"))
        r = self.run_te("o_noann", videos_dir=self.vdir, annotation_dir=self.tmp / "no_ann")
        self.assertIn("no annotation file", r["sheets"]["videos"]["v1"]["note"])

    def test_no_sheets_and_max_sheets(self):
        r = self.run_te("o_off", sheets=False)
        self.assertFalse((self.tmp / "o_off" / "sheets").exists())
        self.assertEqual({k: v for k, v in r["sheets"].items() if k != "skip_text"},
                         {"enabled": False, "off_reason": "`--no-sheets`", "dir": "sheets", "n": 0, "dropped": 0, "videos": {}, "n_problems": 2})
        self.assertIn("no sheets written, reason: `--no-sheets`", (self.tmp / "o_off" / "report.md").read_text(encoding="utf-8"))
        r = self.run_te("o_cap", max_sheets=1)
        self.assertEqual(sorted(p.name for p in (self.tmp / "o_cap" / "sheets" / "v1").glob("*.jpg")), ["p1.jpg"])
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            te.main(["--dataset", str(self.data), "--templates", str(self.tdir), "--out", str(self.tmp / "o_cli"), "--problems-only",
                     "--no-sheets", "--no-plots", "--max-lag", "3"])
        self.assertFalse((self.tmp / "o_cli" / "sheets").exists())

    def test_sheets_in_all_queries_mode_show_the_involved_hypotheses_only(self):
        r = self.run_te("o_allq", queries="all")
        self.assertEqual(r["sheets"]["n"], 2)
        md = (self.tmp / "o_allq" / "sheets" / "v1" / "index.md").read_text(encoding="utf-8")
        self.assertIn("Queries: all", md)
        self.assertIn("| [p1](p1.jpg) | swap | 5 | [1, 2] | [1, 2] | 4 | 3 | 2 | 1 | - |", md)         # z3 (h9) is a query of the block, not of the sheet

    # ---- wide galleries: parts, ordering, marks over the whole gallery, no overlapping texts

    def wide(self, n_gallery, n_queries=4, seed=0):
        """Involved h1 and h2 (two query crops each at frames 3 and 4) and n_gallery crops at T = 5 (h1, h2 and others, random embeddings)."""
        rng = np.random.RandomState(seed)
        spec = {}
        for h in (1, 2):
            for f in (3, 4):
                spec[f"q{h}_{f}"] = (h, f, str(h), rng.randn(8), (0, 0))
        for i in range(n_gallery):
            hypo = i + 1 if i < 2 else 100 + i
            spec[f"g{i}"] = (hypo, 5, None if i % 7 == 3 else str(1 + i % 3), rng.randn(8), None if i % 5 == 0 else (i, 0))
        crops, emb = objects(spec)
        p = {"problem_id": "w", "type": "swap", "frame": 5, "hypo_ids": [1, 2], "gt_ids": [1, 2], "note": None}
        lv, rows, st = te.scan_problems(crops, emb, [p], 30.0, 3, EDGES, 3.0, 40.0)
        keyed = {(r["T"], r["query_crop_uid"]): r for r in rows}
        by_h = {h: [c for c in crops.values() if c.hypo == h and c.frame < 5] for h in (1, 2)}
        gal = [c for c in crops.values() if c.frame == 5]
        return self.ls.sheet_layout(p, gal, by_h, emb, keyed, "v1", "involved", "m", 3, n_queries), crops, emb

    def test_parts_columns_and_marks_for_five_sixteen_seventeen_35_and_120_crops(self):
        ls = self.ls
        for n, parts in ((5, 1), (16, 1), (17, 2), (35, 3), (120, 8)):
            lay, _, _ = self.wide(n)
            self.assertEqual(len(lay["parts"]), parts, n)
            self.assertEqual([len(p["cols"]) for p in lay["parts"]], [16] * (parts - 1) + [n - 16 * (parts - 1)], n)
            self.assertEqual(sorted(c for p in lay["parts"] for c in p["cols"]), list(range(n)))            # every column exactly once
            self.assertGreaterEqual(lay["tile"], ls.MIN_TILE)
            self.assertEqual(lay["tile"], ls.tile_for(len(lay["parts"][0]["cols"])))
            if n <= 16:
                self.assertEqual(lay["parts"][0]["cols"], list(range(n)))                                   # sorted by hypothesis id
                self.assertEqual([g["crop"].hypo for g in lay["gallery"]], sorted(g["crop"].hypo for g in lay["gallery"]))
            else:
                self.assertEqual(lay["parts"][0]["cols"][:2], [0, 1])                                        # involved h1, h2 first
                self.assertTrue(all(lay["gallery"][j]["involved"] for j in lay["parts"][0]["cols"][:2]))
                best = np.max([[c["cos"] for c in r["cells"]] for b in lay["blocks"] for r in b["rows"]], axis=0)
                rest = lay["order"][2:]
                self.assertEqual([round(float(best[j]), 6) for j in rest], sorted((round(float(best[j]), 6) for j in rest), reverse=True))
                self.assertEqual(lay["parts"][1]["text"], f"part 2/{parts}, columns 17-{min(32, n)} of {n}")
            # marks over the whole gallery: exactly one top1 / own per row among ALL cells, equal to a brute-force argmax
            for b in lay["blocks"]:
                for r in b["rows"]:
                    cos = np.array([c["cos"] for c in r["cells"]])
                    own = np.array([c["own"] for c in r["cells"]])
                    self.assertEqual(sum(c["top1_all"] for c in r["cells"]), 1)
                    self.assertEqual(int(np.argmax(cos)), r["marks"]["top1_all"])
                    self.assertEqual(int(np.argmax(np.where(own, -np.inf, cos))), r["marks"]["top1_cross"])
                    self.assertEqual(sum(c["top1_cross"] for c in r["cells"]), 1)
                    self.assertEqual(sum(c["own"] for c in r["cells"]), 1)

    def test_row_text_names_the_part_of_a_mark_that_is_elsewhere(self):
        lay, _, _ = self.wide(35)
        part_of = {c: p["index"] for p in lay["parts"] for c in p["cols"]}
        seen = 0
        for k, part in enumerate(lay["parts"]):
            for b in lay["blocks"]:
                for r in b["rows"]:
                    got = {l.split(" in ")[0]: l.split(" in ")[1] for l in self.ls.row_lines(lay, r, k) if l.startswith(("top1 in", "best pos in"))}
                    for what, keys in (("top1", (("top1_cross", "cross"), ("top1_all", "all"))), ("best pos", (("pos_cross", "cross"), ("pos_all", "all")))):
                        want = [f"{sc} p{part_of[r['marks'][key]]}" for key, sc in keys
                                if r["marks"][key] is not None and r["marks"][key] not in part["cols"]]
                        self.assertEqual(got.get(what), ", ".join(want) or None, (k, what))
                        seen += len(want)
        self.assertGreater(seen, 0)                                                                          # the case does occur
        one, _, _ = self.wide(16)
        self.assertEqual(len(self.ls.row_lines(one, one["blocks"][0]["rows"][0], 0)), 4)                  # one part: no location lines

    def test_no_text_overlaps_and_everything_is_inside_at_any_gallery_size(self):
        ls = self.ls
        for n in (5, 16, 17, 35, 120):
            lay, _, _ = self.wide(n)
            for k in range(len(lay["parts"])):
                g = ls.sheet_geometry(lay, k, ctx_h=200)
                tile = g["tile"]
                self.assertGreaterEqual(tile, 80)
                boxes = [t["box"] for t in g["texts"]]
                rects = [(c["x"] - 1, c["y"] - 1, c["x"] + tile + 1, c["y"] + tile + 1) for c in g["col_tiles"]] + \
                        [(r["x"] - 1, r["y"] - 1, r["x"] + tile + 1, r["y"] + tile + 1) for r in g["rows"]] + \
                        [(0, g["ctx_y"], g["W"], g["ctx_y"] + 200)]
                for i, a in enumerate(boxes):
                    self.assertTrue(0 <= a[0] and a[2] <= g["W"] and 0 <= a[1] and a[3] <= g["H"], (n, k, g["texts"][i]["text"], a))
                    for b in boxes[i + 1:]:
                        self.assertFalse(ls.boxes_overlap(a, b), (n, k, g["texts"][i]["text"], a, b))
                    for rc in rects:
                        self.assertFalse(ls.boxes_overlap(a, rc), (n, k, g["texts"][i]["text"], a, rc))
                # a cell's texts stay inside the cell
                for ce in g["cells"]:
                    inside = [t["box"] for t in g["texts"] if ce["x"] <= t["x"] < ce["x"] + tile and ce["y"] <= t["y"] - 3 < ce["y"] + tile]
                    for bx in inside:
                        self.assertTrue(ce["x"] <= bx[0] and bx[2] <= ce["x"] + tile and ce["y"] <= bx[1] and bx[3] <= ce["y"] + tile, (n, bx))
                # the rows' text lines fit in the row height
                self.assertGreaterEqual(g["row_h"], ls.LINE * max(len(ls.row_lines(lay, r, k)) for b in lay["blocks"] for r in b["rows"]))

    def test_a_35_crop_gallery_is_written_in_three_parts_with_the_index_listing_them(self):
        lay, crops, emb = self.wide(35)
        with contextlib.redirect_stderr(io.StringIO()):
            imgs = [self.ls.draw_sheet(lay, k, self.ls._Tiles(lay["tile"])) for k in range(3)]
        self.assertEqual({im.shape[1] for im in imgs}, {lay["width"]})
        self.assertTrue(all(im.shape[0] > 400 for im in imgs))
        self.assertEqual([self.ls.part_name("w", k) for k in range(3)], ["w.jpg", "w_p2.jpg", "w_p3.jpg"])
        rows = [{"problem_id": "w", "type": "swap", "T": 5, "hypo_id": c.hypo, "query_crop_uid": c.crop_uid, "rank_best_pos_all": None,
                 "rank_best_pos_cross_track": None} for c in crops.values() if c.frame < 5]
        out = self.tmp / "o_parts"
        p = {"problem_id": "w", "type": "swap", "frame": 5, "hypo_ids": [1, 2], "gt_ids": [1, 2]}
        with contextlib.redirect_stderr(io.StringIO()):
            res = self.ls.write_video_sheets(out, "v1", [p], crops, emb, rows, max_lag=3, queries_mode="involved", model="m")
        self.assertEqual(sorted(f.name for f in (out / "sheets" / "v1").glob("*.jpg")), ["w.jpg", "w_p2.jpg", "w_p3.jpg"])
        md = (out / "sheets" / "v1" / "index.md").read_text(encoding="utf-8")
        self.assertIn("| [w](w.jpg) | swap | 5 | [1, 2] | [1, 2] | 4 | 35 | - | - | [p2](w_p2.jpg), [p3](w_p3.jpg) |", md)
        self.assertEqual((res["n"], res["entries"][0]["n_parts"]), (1, 3))

    def test_index_counts_each_query_crop_once_when_problems_share_a_hypothesis(self):
        data, tdir = self.tmp / "ts_shared", self.tmp / "t_shared"
        probs = PROBLEMS_P[:1] + [{"problem_id": "p5", "type": "swap", "frame": 5, "hypo_ids": [2], "gt_ids": [1], "note": None}]
        emb = write_video(data, "v1", spec_tracks(SPEC_P), probs, with_images=False)
        write_templates(data, tdir, "v1", emb)
        with contextlib.redirect_stderr(io.StringIO()):
            te.run(data, tdir, self.tmp / "o_shared", max_lag=3, d_bins=EDGES, problems_only=True, make_plots=False)
        csv = csv_rows(self.tmp / "o_shared" / "per_problem_lag.csv")
        md = (self.tmp / "o_shared" / "sheets" / "v1" / "index.md").read_text(encoding="utf-8")
        for pid, n in (("p1", 4), ("p5", 2)):
            self.assertEqual(len({r["query_crop_uid"] for r in csv if r["problem_id"] == pid}), n)
            self.assertIn(f"| [{pid}]({pid}.jpg) | swap | 5 | ", md)
            line = [l for l in md.splitlines() if l.startswith(f"| [{pid}]")][0]
            self.assertEqual(line.split("|")[6].strip(), str(n), line)

    def test_max_sheets_reports_written_and_dropped(self):
        r = self.run_te("o_cap2", max_sheets=1)
        self.assertEqual((r["sheets"]["n"], r["sheets"]["dropped"]), (1, 1))
        rep = (self.tmp / "o_cap2" / "report.md").read_text(encoding="utf-8")
        self.assertIn("`--max-sheets 1`: 1 sheets written, 1 dropped by the cap.", rep)
        self.assertIn("- v1: 1 sheets; 1 dropped by --max-sheets", rep)
        self.assertIn("1 more sheet(s) of this video were not written (--max-sheets)", (self.tmp / "o_cap2" / "sheets" / "v1" / "index.md").read_text(encoding="utf-8"))

    def test_cli_checks_and_warnings(self):
        base = ["--dataset", str(self.data), "--templates", str(self.tdir), "--max-lag", "3", "--no-plots"]
        for bad in ("0", "-2"):
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                te.main([*base, "--out", str(self.tmp / "o_bad"), "--problems-only", "--sheet-queries", bad])
            self.assertIn("must be >= 1", err.getvalue())
        with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()):
            te.main([*base, "--out", str(self.tmp / "o_w1"), "--problems-only", "--videos-dir", str(self.vdir)])
        self.assertIn("needs both --videos-dir and --annotation-dir", err.getvalue())
        with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()):
            te.main([*base, "--out", str(self.tmp / "o_w2"), "--max-sheets", "3", "--sheet-queries", "2"])
        self.assertIn("--sheet-queries, --max-sheets ignored without --problems-only", err.getvalue())
        self.assertFalse((self.tmp / "o_w2" / "sheets").exists())

    def test_the_capture_is_released_on_every_path(self):
        class Cap:
            released = 0
            def __init__(self, opened=True): self.opened = opened
            def isOpened(self): return self.opened
            def grab(self): return False
            def read(self): return False, None
            def release(self): Cap.released += 1
        for opened in (False, True):
            with mock.patch.object(self.ls.cv2, "VideoCapture", return_value=Cap(opened)):
                self.assertEqual(self.ls.read_frames(Path("x.mp4"), [3]), {})
        self.assertEqual(Cap.released, 2)

    def test_labels_stay_inside_the_panel(self):
        img = np.zeros((100, 200, 3), np.uint8)
        self.ls.label(img, "GT12", (190, 140), self.ls.BLUE)                                          # beyond the right and bottom edge
        white = np.argwhere((img == 255).all(2))
        self.assertTrue(len(white) > 0 and white[:, 0].max() < 100 and white[:, 1].max() < 200)
        pan = self.ls.context_panel(np.zeros((100, 200, 3), np.uint8), [], [], {5: [("7", (10, 80, 30, 18))]}, 5, 200)   # box at the bottom
        rows = np.argwhere((pan == 255).all(2))[:, 0]
        self.assertTrue(len(rows) > 0 and rows.max() < 82)                                           # label above the box, not below it


class BruteForceTest(unittest.TestCase):
    def test_vectorised_path_equals_a_python_loop(self):
        rng = np.random.RandomState(3)
        n_lag, edges, gate_m, gate_speed, fps = 6, (2, 6, 15), 3.0, 40.0, 30.0
        spec = {}
        for f in range(1, 21):
            for k in range(rng.randint(1, 5)):
                hypo = int(rng.randint(1, 6))
                if any(v[0] == hypo and v[1] == f for v in spec.values()):
                    continue
                ident = None if rng.rand() < 0.15 else str(rng.randint(1, 5))
                pos = None if rng.rand() < 0.2 else tuple(rng.uniform(0, 40, 2))
                spec[f"c{f}_{k}"] = (hypo, f, ident, rng.randn(8), pos)
        crops, emb = objects(spec)
        res = te.summarise(te.scan_video(crops, emb, fps, n_lag, 1, edges, gate_m, gate_speed))["scopes"]
        by_frame = {}
        for uid, c in crops.items():
            by_frame.setdefault(c.frame, []).append(c)
        unit = lambda v: v / np.linalg.norm(v)
        for sc in te.SCOPES:
            pos_l = {k: [] for k in range(1, n_lag + 1)}
            neg_l = {k: [] for k in range(1, n_lag + 1)}
            counts = {}
            top = {(k, g): [0, 0] for k in range(1, n_lag + 1) for g in te.GATES}
            for T, gal in by_frame.items():
                for k in range(1, n_lag + 1):
                    for q in by_frame.get(T - k, []):
                        cand = [g for g in gal if sc == "all" or g.hypo != q.hypo]
                        scored = {}
                        for g in cand:
                            s = float(unit(emb[q.crop_uid]) @ unit(emb[g.crop_uid]))
                            d = None if q.position is None or g.position is None else float(np.hypot(*np.subtract(q.position, g.position)))
                            if q.identity is not None and g.identity is not None:
                                (pos_l if q.identity == g.identity else neg_l)[k].append(s)
                                b = len(edges) + 1 if d is None else int(np.searchsorted(edges, d, side="right"))
                                counts.setdefault(b, [0, 0])[0 if q.identity == g.identity else 1] += 1
                            scored[g.crop_uid] = (s, d, g)
                        if not any(q.identity is not None and g.identity == q.identity for g in cand):
                            continue
                        for gate in te.GATES:
                            allowed = [v for v in scored.values()
                                       if gate == "none" or v[1] is None or v[1] <= gate_m + gate_speed * k / fps]
                            top[(k, gate)][0] += 1
                            if allowed and max(allowed, key=lambda v: (v[0], -v[2].hypo))[2].identity == q.identity:
                                top[(k, gate)][1] += 1
            for k in range(1, n_lag + 1):
                r = res[sc]["per_lag"][k - 1]
                self.assertEqual((r["n_pos"], r["n_neg"]), (len(pos_l[k]), len(neg_l[k])), (sc, k))
                if pos_l[k] and neg_l[k]:
                    brute = np.mean([1.0 if p > n else 0.5 if p == n else 0.0 for p in pos_l[k] for n in neg_l[k]])
                    self.assertAlmostEqual(r["auc"], brute, delta=2e-3, msg=(sc, k))
                for gate in te.GATES:
                    self.assertEqual([r["top"][gate]["n_scored"], r["top"][gate]["n_hit"]], top[(k, gate)], (sc, k, gate))
            for b, (p, n) in counts.items():
                self.assertEqual((res[sc]["per_dbin"][b]["n_pos"], res[sc]["per_dbin"][b]["n_neg"]), (p, n), (sc, b))


if __name__ == "__main__":
    unittest.main()
