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
