"""recovery_eval on tiny hand-built videos (no GPU); every number is worked out in the comments.

Embeddings (3-d) E0 [1,0,0], E1 [0,1,0], E2 [0,0,1], Z [0,.6,.8]. Defaults: window 60, 3 parts x 2 crops, gate 3 m + 40 m/s, fps 30 (4.33 m
one frame after the last history crop, 5.67 m two frames after).

Video v1 (validation), swap P1 at T = 10, hypotheses 1 and 2 (GT 1 and 2, swapped at T). History (frames 7, 8, 9; 3 crops < 3 x 2: all of them,
one per part): h1 (GT 1) E0 E0 E1 at (0,0); h2 (GT 2) E2 E2 E2 at (4,0); h9 (GT 3) one crop at frame 9, Z at (20,0) (one part: start = mid = end).
  gallery columns h1 [mean (.894,.447,0), start E0, mid E0, end E1], h2 [E2 everywhere], h9 [Z everywhere].
Post-event crops (frame, hypo, GT, embedding, position):
  q1 (10, h1, "2", E2, none)       scores h1 0, h2 1.0, h9 .8      own h1 = wrong        top-1 h2 correct (rank 1)            CORRECTED
  q2 (11, h1, "2", Z, (0,0))       h1 .268, h2 .8, h9 1.0          own wrong             top-1 h9 wrong (rank 2); gate (h9 out) h2 right
  q3 (10, h2, "1", E0, (30,0))     h1 .894, h2 0, h9 0             own h2 = wrong        top-1 h1 correct (rank 1)            CORRECTED; gate: all out = miss
  q4 (11, h2, "1", E1, (4,0))      h1 .447, h2 0, h9 .6            own wrong             top-1 h9 wrong (rank 2); gate (h9 out) h1 right
  q5 (10, h9, "3", Z, (20,0))      h1 .268, h2 .8, h9 1.0          own h9 = correct      top-1 h9 correct                     same     (queries all)
  q6 (11, h9, "3", E2, (20,0))     h1 0, h2 1.0, h9 .8             own correct           top-1 h2 wrong (rank 2)              HARMED   (queries all)
  q7 (12, h2, no GT, E0, (4,0)) not scored (no GT)       q8 (12, h1, "9", E1, none) not scored (no correct track in the gallery)
Variants, top-1 correct for q1..q4: mean 1 0 1 0, max 1 0 1 1 (q4: h1's end crop E1 gives 1.0), start 1 0 1 0, mid 1 0 1 0, end 1 0 1 1 (q3: all tie at 0, h1 first).
Involved queries (h1, h2): 6 queries, 4 scored, tracker 0/4, re-ID 2/4, corrected 2, harmed 0. All queries (+ h9): 8 queries, 6 scored, tracker 2/6, re-ID 3/6, corrected 2,
harmed 1.  Track-level queries: h1 (post crops q1 q2 q8, GT "2" by 2 votes) top-1 h9 wrong; h2 (q3 q4 q7, GT "1") mean = h1's mean: top-1 h1 correct.
Problems of v1 that are skipped: p5 (T = 100: no crop in 40..99), p6 (T = 14, hypothesis 1: no post-event crop in 14..23).

Video v2 (test), switch P2 at T = 10, hypotheses 3 and 4 (GT 7): history h3 (GT 7) frames 8, 9 E0 E1 (2 crops: 2 parts, start E0, mid = end = E1), h5 (GT 8) frame 9 E2.
  q = [.8,.6,0]: h3 mean (.707,.707,0) -> .99, start .8, mid/end .6, max .8; h5 0.
  r1 (10, h4, "7", q): own absent, top-1 h3 correct     r2 (11, h4, "7", q): same     r3 (10, h3, "8", E2): own h3 (GT 7) wrong, top-1 h5 (GT 8) correct
  r4 (11, h3, "7", E0): own correct, top-1 h3 correct.   -> 4 scored, tracker 1/4, re-ID 4/4, corrected 3 (2 absent, 1 wrong), harmed 0.
"""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from problem_extractor import full_eval as fe
from problem_extractor import lag_sheets as ls
from problem_extractor import recovery_eval as rv
from problem_extractor import recovery_sheets as rs
from problem_extractor.event_eval import Crop
from problem_extractor.tests.test_event_eval import write_templates, write_video
from problem_extractor.tests.test_temporal_eval import csv_rows, spec_tracks

E0, E1, E2, Z = [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, .6, .8]
Q = [.8, .6, 0]
SPEC1 = {"a7": (1, 7, "1", E0, (0, 0)), "a8": (1, 8, "1", E0, (0, 0)), "a9": (1, 9, "1", E1, (0, 0)),
         "b7": (2, 7, "2", E2, (4, 0)), "b8": (2, 8, "2", E2, (4, 0)), "b9": (2, 9, "2", E2, (4, 0)),
         "z9": (9, 9, "3", Z, (20, 0)),
         "q1": (1, 10, "2", E2, None), "q2": (1, 11, "2", Z, (0, 0)), "q3": (2, 10, "1", E0, (30, 0)), "q4": (2, 11, "1", E1, (4, 0)),
         "q5": (9, 10, "3", Z, (20, 0)), "q6": (9, 11, "3", E2, (20, 0)),
         "q7": (2, 12, None, E0, (4, 0)), "q8": (1, 12, "9", E1, None)}
PROBLEMS1 = [
    {"problem_id": "p1", "type": "swap", "frame": 10, "hypo_ids": [1, 2], "gt_ids": [1, 2], "note": None},
    {"problem_id": "p3", "type": "miss_cov", "frame": 10, "hypo_ids": [], "gt_ids": [1], "note": None},
    {"problem_id": "p4", "type": "switch", "frame": None, "hypo_ids": [1, 11], "gt_ids": [1], "note": "no box"},
    {"problem_id": "p5", "type": "swap", "frame": 100, "hypo_ids": [1, 2], "gt_ids": [1, 2], "note": None},
    {"problem_id": "p6", "type": "swap", "frame": 14, "hypo_ids": [1], "gt_ids": [1], "note": None}]
SPEC2 = {"c8": (3, 8, "7", E0, (30, 0)), "c9": (3, 9, "7", E1, (30, 0)), "d9": (5, 9, "8", E2, (50, 0)),
         "r1": (4, 10, "7", Q, (30, 0)), "r2": (4, 11, "7", Q, (30, 0)), "r3": (3, 10, "8", E2, (50, 0)), "r4": (3, 11, "7", E0, (30, 0))}
PROBLEMS2 = [{"problem_id": "p2", "type": "switch", "frame": 10, "hypo_ids": [3, 4], "gt_ids": [7], "note": None}]


def cr(frame, ident=None, hypo=1, pos=None, uid=None):
    uid = uid or f"u{hypo}_{frame}"
    return Crop(uid, Path(uid), frame, hypo, ident, (0, 0, 1, 1), pos, None, None)


def frames_of(*crop_lists):
    """by_frame index of a video: frame -> crops sorted by crop_uid (what recovery_eval.run builds once per video)."""
    out = {}
    for c in sorted((c for cs in crop_lists for c in cs), key=lambda c: (c.frame, c.crop_uid)):
        out.setdefault(c.frame, []).append(c)
    return out


def rows_of(path, **where):
    return [r for r in csv_rows(path) if all(r[k] == str(v) for k, v in where.items())]


class SamplingTest(unittest.TestCase):
    def frames(self, parts):
        return [[c.frame for c in p] for p in parts]

    def test_three_parts_of_two(self):
        cs = [cr(f) for f in range(12)]
        self.assertEqual(self.frames(rv.sample_parts(cs, 3, 2)), [[0, 3], [4, 7], [8, 11]])       # groups of 4, evenly spaced 2 per group
        self.assertEqual(self.frames(rv.sample_parts(cs[::-1], 3, 2)), [[0, 3], [4, 7], [8, 11]])  # sorted by frame first
        cs7 = [cr(f) for f in range(7)]
        self.assertEqual(self.frames(rv.sample_parts(cs7, 3, 2)), [[0, 2], [3, 4], [5, 6]])      # groups 3, 2, 2
        self.assertEqual(self.frames(rv.sample_parts(cs, 3, 1)), [[2], [6], [10]])               # one per group: the middle one
        self.assertEqual(self.frames(rv.sample_parts([cr(f) for f in range(10)], 2, 3)), [[0, 2, 4], [5, 7, 9]])

    def test_fewer_crops_than_parts_times_per_part_or_than_parts(self):
        cs = [cr(f) for f in range(5)]
        self.assertEqual(self.frames(rv.sample_parts(cs, 3, 2)), [[0, 1], [2, 3], [4]])          # 5 < 6: all crops, groups 2, 2, 1
        self.assertEqual(self.frames(rv.sample_parts(cs[:2], 3, 2)), [[0], [1]])                  # 2 < 3: one part per crop
        self.assertEqual(self.frames(rv.sample_parts(cs[:1], 3, 2)), [[0]])                       # one crop: one part

    def test_window_and_identity_and_purity(self):
        by = {1: [cr(f, i, 1) for f, i in ((1, "10"), (2, "2"), (3, "2"), (4, "10"), (5, "7"))],   # frame 5 = T is not history
              2: [cr(60, "1", 2), cr(0, "1", 2)],                                                  # T = 5: nothing in the window of 4
              3: [cr(1, None, 3), cr(2, None, 3)]}
        tr = rv.build_tracks(frames_of(*by.values()), 5, 4, 3, 2)
        self.assertEqual([t.hypo for t in tr], [1, 3])
        t1, t3 = tr
        self.assertEqual((t1.identity, t1.tied, t1.purity, t1.mixed), ("2", ("2", "10"), 0.5, True))   # 10, 2, 2, 10 tie -> numeric 2; a tie is mixed
        self.assertEqual((t3.identity, t3.purity, t3.mixed, t3.tied), (None, 0.0, False, ()))        # no GT at all: not `mixed`, simply unlabelled
        self.assertEqual((t1.last.frame, len(t1.crops)), (4, 4))
        self.assertEqual((rv.build_tracks(frames_of(*by.values()), 5, 3, 3, 2)[0].hypo), 1)           # window 3: frames 2..4 still has h1

    def test_identity_and_purity_come_from_the_whole_window_not_from_the_sampled_crops(self):
        # 12 crops (frames 1..12); the sampled ones (3 parts x 1) are indexes 2, 6, 10 = frames 3, 7, 11, all "1"; 9 of the 12 crops are "2"
        c4 = [cr(f, "1" if f in (3, 7, 11) else "2", 4) for f in range(1, 13)]
        t4 = rv.build_tracks(frames_of(c4), 13, 12, 3, 1)[0]
        self.assertEqual((t4.identity, t4.n_per_part), ("2", [1, 1, 1]))
        self.assertAlmostEqual(t4.purity, 9 / 12)
        self.assertEqual((t4.sampled_purity, t4.mixed), (0.0, False))                                 # sampled crops: 0 of 3 are "2"; 75% >= 60%: not mixed
        # the audit case: 13 crops, 7 x "96" (frames 5..11) and 6 x "95" (frames 12..17): the window says 96, the 6 sampled crops tie 3-3 (-> 95)
        c = [cr(f, "96" if f <= 11 else "95", 1) for f in range(5, 18)]
        t = rv.build_tracks(frames_of(c), 20, 60, 3, 2)[0]
        self.assertEqual([[x.frame for x in p] for p in t.parts], [[5, 9], [10, 13], [14, 17]])
        self.assertEqual((t.identity, t.tied, t.mixed), ("96", ("96",), True))
        self.assertAlmostEqual(t.purity, 7 / 13)
        self.assertEqual(t.sampled_purity, 0.5)
        # unlabelled crops are not in the denominators: 3 x "5", 2 x None -> purity 1.0
        t = rv.build_tracks(frames_of([cr(1, "5"), cr(2, None), cr(3, "5"), cr(4, None), cr(5, "5")]), 9, 60, 3, 2)[0]
        self.assertEqual((t.identity, t.purity, t.mixed), ("5", 1.0, False))


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="probex_rv_"))
        cls.data, cls.tdir = cls.tmp / "ts", cls.tmp / "t"
        emb = write_video(cls.data, "v1", spec_tracks(SPEC1), PROBLEMS1, with_images=True)
        write_templates(cls.data, cls.tdir, "v1", emb, split="validation")
        emb = write_video(cls.data, "v2", spec_tracks(SPEC2), PROBLEMS2, with_images=True)
        write_templates(cls.data, cls.tdir, "v2", emb, split="test")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def go(self, name, **kw):
        kw.setdefault("sheets", False)
        kw.setdefault("make_plots", False)
        with contextlib.redirect_stderr(io.StringIO()) as err:
            res = rv.run(self.data, self.tdir, self.tmp / name, **kw)
        self.last_err = err.getvalue()
        return res

    def m(self, res, ty="both", variant="mean", gate="none"):
        return res["summary"][ty][variant][gate]


class RunTest(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        with contextlib.redirect_stderr(io.StringIO()) as err:
            cls.inv = rv.run(cls.data, cls.tdir, cls.tmp / "inv", sheets=False)
            cls.all = rv.run(cls.data, cls.tdir, cls.tmp / "all", queries="all", sheets=False, make_plots=False)
        cls.err = err.getvalue()

    def test_query_set_offsets_and_missing_frames(self):
        q = csv_rows(self.tmp / "inv" / "per_query.csv")
        v1 = [r for r in q if r["video"] == "v1"]
        self.assertEqual([(r["hypo"], r["frame"], r["offset"]) for r in v1],
                         [("1", "10", "0"), ("2", "10", "0"), ("1", "11", "1"), ("2", "11", "1"), ("1", "12", "2"), ("2", "12", "2")])   # frames 13..19 do not exist
        self.assertEqual(len(v1), 6)
        self.assertEqual(len([r for r in q if r["video"] == "v2"]), 4)
        self.assertEqual([r["scored"] for r in v1], ["1", "1", "1", "1", "0", "0"])                 # q7 no GT, q8 no correct track
        a = csv_rows(self.tmp / "all" / "per_query.csv")
        self.assertEqual(len([r for r in a if r["video"] == "v1"]), 8)
        self.assertEqual({r["hypo"] for r in a if r["video"] == "v1"}, {"1", "2", "9"})

    def test_post_frames_and_offset(self):
        r2 = self.go("pf2", post_frames=2)
        self.assertEqual(self.m(r2)["n_queries"], 8)                                              # v1: q1..q4 + v2: 4
        self.assertEqual(self.m(self.go("po1", post_offset=1, post_frames=2))["n_queries"], 4 + 2)   # v1 frames 11, 12 (q2 q4 q7 q8), v2 frame 11 (r2 r4)
        rows = rows_of(self.tmp / "po1" / "per_query.csv", video="v1")
        self.assertEqual(sorted({(r["frame"], r["offset"]) for r in rows}), [("11", "0"), ("12", "1")])

    def test_own_status_in_the_three_cases(self):
        q = {(r["video"], r["frame"], r["hypo"]): r for r in csv_rows(self.tmp / "all" / "per_query.csv")}
        self.assertEqual([q[("v1", f, h)]["own_status"] for f, h in (("10", "1"), ("11", "1"), ("10", "2"), ("11", "2"))], ["own_wrong"] * 4)
        self.assertEqual([q[("v1", f, "9")]["own_status"] for f in ("10", "11")], ["own_correct"] * 2)
        self.assertEqual([q[("v2", f, "4")]["own_status"] for f in ("10", "11")], ["own_absent"] * 2)    # h4 has no history crop
        self.assertEqual((q[("v2", "10", "3")]["own_status"], q[("v2", "11", "3")]["own_status"]), ("own_wrong", "own_correct"))

    def test_verdicts_and_counts(self):
        q = {(r["video"], r["frame"], r["hypo"]): r for r in csv_rows(self.tmp / "all" / "per_query.csv")}
        want = {("10", "1"): "CORRECTED", ("11", "1"): "same", ("10", "2"): "CORRECTED", ("11", "2"): "same", ("10", "9"): "same", ("11", "9"): "HARMED",
                ("12", "2"): "-", ("12", "1"): "-"}
        for (f, h), v in want.items():
            self.assertEqual(q[("v1", f, h)]["verdict"], v, (f, h))
        m = self.m(self.inv, "swap")
        self.assertEqual((m["n_queries"], m["n_scored"], m["own_correct"], m["own_wrong"], m["own_absent"]), (6, 4, 0, 4, 0))
        self.assertEqual((m["corrected"], m["harmed"], m["net"], m["top1"], m["tracker_acc"], m["fix_share"], m["break_share"]),
                         (2, 0, 2, 0.5, 0.0, 0.5, None))
        self.assertEqual(m["table"], {"own_correct": {"top1_correct": 0, "top1_wrong": 0}, "own_wrong": {"top1_correct": 2, "top1_wrong": 2},
                                      "own_absent": {"top1_correct": 0, "top1_wrong": 0}})
        self.assertEqual((m["top3"], m["mean_rank"]), (1.0, 1.5))                                  # ranks 1, 2, 1, 2
        sw = self.m(self.inv, "switch")
        self.assertEqual((sw["n_queries"], sw["n_scored"], sw["own_correct"], sw["own_wrong"], sw["own_absent"]), (4, 4, 1, 1, 2))
        self.assertEqual((sw["corrected"], sw["harmed"], sw["net"], sw["top1"], sw["tracker_acc"], sw["fix_share"], sw["break_share"]),
                         (3, 0, 3, 1.0, 0.25, 1.0, 0.0))
        both = self.m(self.inv)
        self.assertEqual((both["n_scored"], both["corrected"], both["harmed"], both["net"], both["top1"], both["tracker_acc"]), (8, 5, 0, 5, 0.75, 0.125))
        self.assertAlmostEqual(both["fix_share"], 5 / 7)
        a = self.m(self.all, "swap")
        self.assertEqual((a["n_queries"], a["n_scored"], a["own_correct"], a["corrected"], a["harmed"], a["net"], a["top1"]), (8, 6, 2, 2, 1, 1, 0.5))
        self.assertEqual((a["tracker_acc"], a["fix_share"], a["break_share"]), (2 / 6, 0.5, 0.5))
        self.assertEqual(a["table"]["own_correct"], {"top1_correct": 1, "top1_wrong": 1})
        self.assertEqual(self.m(self.all, "switch")["n_queries"], 4 + 0 + 0 + 0)                   # no other hypothesis has a post crop in v2

    def test_variants(self):
        for v, want in (("mean", 2), ("max", 3), ("start", 2), ("mid", 2), ("end", 3)):
            m = self.m(self.inv, "swap", v)
            self.assertEqual((m["n_scored"], round(m["top1"] * 4)), (4, want), v)
        self.assertEqual(self.m(self.inv, "swap", "max")["mean_rank"], 1.25)                        # ranks 1, 2, 1, 1
        sw = {v: self.m(self.inv, "switch", v)["top1"] for v in ("mean", "max", "start", "mid", "end")}
        self.assertEqual(sw, {"mean": 1.0, "max": 1.0, "start": 1.0, "mid": 1.0, "end": 1.0})
        row = rows_of(self.tmp / "inv" / "per_query.csv", video="v1", frame=11, hypo=2)[0]          # q4
        self.assertEqual([row[f"top1_correct_{v}"] for v in ("mean", "max", "start", "mid", "end")], ["0", "1", "0", "0", "1"])
        self.assertEqual([row[f"rank_{v}"] for v in ("mean", "max", "start", "mid", "end")], ["2", "1", "2", "2", "1"])
        self.assertAlmostEqual(float(row["score_top1_mean"]), .6, places=5)
        self.assertAlmostEqual(float(row["score_best_correct_mean"]), .4472136, places=5)

    def test_gate(self):
        g = self.m(self.inv, "swap", "mean", "dist")
        self.assertEqual((g["n_scored"], round(g["top1"] * 4), g["mean_rank"], g["n_ranked"]), (4, 3, 1.0, 3))   # q3: every track out = a miss
        rows = {(r["frame"], r["hypo"]): r for r in csv_rows(self.tmp / "inv" / "per_query.csv") if r["video"] == "v1"}
        self.assertEqual([rows[k]["top1_correct_dist"] for k in (("10", "1"), ("11", "1"), ("10", "2"), ("11", "2"))], ["1", "1", "0", "1"])
        self.assertEqual(rows[("10", "2")]["rank_first_correct_dist"], "")
        self.assertEqual(rows[("11", "1")]["rank_first_correct_dist"], "1")                         # h9 (20 m) out: h2 is first
        self.assertEqual(rv.verdict({"scored": True, "status": "own_wrong", (rv.HEAD, "dist"): {"top1_correct": True}}, gate="dist"), "CORRECTED")

    def test_gate_distance_and_unknown_positions(self):
        t = [SimpleNamespace(hypo=1, identity="1", purity=1.0, mixed=False, tied=("1",), last=cr(9, pos=(0, 0)), parts=[[cr(9)]]),
             SimpleNamespace(hypo=2, identity="2", purity=1.0, mixed=False, tied=("2",), last=cr(9, pos=None), parts=[[cr(9)]])]
        U = {"u1_9": np.array([1, 0, 0], np.float32)}
        gal = rv.Gallery(t, U)
        for pos, want in (((4.3, 0), True), ((4.4, 0), False), (None, True)):                      # 3 + 40 * 1 / 30 = 4.333 m one frame later
            r = rv.evaluate(gal, np.array([1, 0, 0], np.float32), "1", 1, 10, pos, 30.0, 3.0, 40.0)
            self.assertEqual(r[("mean", "dist")]["top1_correct"], want, pos)
            self.assertIn(1, list(r[("mean", "dist")]["order"]))                                     # the unknown position (h2) is never gated
        r = rv.evaluate(gal, np.array([1, 0, 0], np.float32), "1", 1, 10, (50, 0), 30.0, 3.0, 40.0)
        self.assertEqual(list(r[("mean", "dist")]["order"]), [1])

    def test_per_offset_table(self):
        by = self.inv["by_offset"]["both"]
        self.assertEqual([(m["n_queries"], m["n_scored"]) for m in by[:4]], [(4, 4), (4, 4), (2, 0), (0, 0)])
        self.assertEqual([m["top1"] for m in by[:3]], [1.0, 0.5, None])                             # offset 0: all right; offset 1: q4 q2 wrong
        self.assertEqual((by[0]["corrected"], by[1]["corrected"]), (4, 1))
        self.assertEqual(len(by), 10)
        self.assertEqual([m["top1"] for m in self.inv["by_offset"]["swap"][:2]], [1.0, 0.0])
        r = (self.tmp / "inv" / "report.md").read_text(encoding="utf-8")
        self.assertIn("| +0 | 4 | 4 | 0 | 3 | 1 | 0.0% (n=3) | 0.0% (n=4) | 100.0% (n=4) | 4 | 0 | +4 |", r)

    def test_threshold_sweep_on_a_tiny_case(self):
        # items (top-1 score, own score, top-1 is own, top-1 correct, status): q1..q4 of the swap (own = wrong for all)
        items = [(1.0, 0.0, 0, 1, 1), (1.0, .2683, 0, 0, 1), (.8944, 0.0, 0, 1, 1), (.6, 0.0, 0, 0, 1)]
        got = {r["threshold"]: (r["overridden"], r["corrected"], r["harmed"], r["net"]) for r in rv.sweep(items, (None, 0.0, .7, .95, 1.01))}
        self.assertEqual(got, {None: (4, 2, 0, 2), 0.0: (4, 2, 0, 2), .7: (3, 2, 0, 2), .95: (2, 1, 0, 1), 1.01: (0, 0, 0, 0)})
        items += [(1.0, 1.0, 1, 1, 0), (1.0, .8, 0, 0, 0)]                                           # q5 own correct and top-1 (kept), q6 own correct, top-1 wrong
        got = {r["threshold"]: (r["overridden"], r["corrected"], r["harmed"], r["net"]) for r in rv.sweep(items, (None, .7, .95, 1.01))}
        self.assertEqual(got, {None: (5, 2, 1, 1), .7: (4, 2, 1, 1), .95: (3, 1, 1, 0), 1.01: (0, 0, 0, 0)})
        self.assertEqual(rv.sweep(items, (None,))[0]["accuracy"], 3 / 6)                             # final: q1 q3 q5 right
        thr = {r["threshold"]: (r["corrected"], r["harmed"], r["net"]) for r in self.all["threshold"]["swap"]}
        self.assertEqual((thr[None], thr[.7], thr[.95]), ((2, 1, 1), (2, 1, 1), (1, 1, 0)))
        self.assertEqual(self.all["threshold"]["swap"][0]["n_scored"], 6)
        self.assertEqual(self.inv["threshold"]["both"][0]["n_scored"], 8)

    def test_track_level_queries(self):
        rows = csv_rows(self.tmp / "inv" / "per_problem.csv")
        r = {(x["problem_id"], x["hypo"]): x for x in rows}
        self.assertEqual(len(rows), 4)
        h1, h2 = r[("p1", "1")], r[("p1", "2")]
        self.assertEqual((h1["n_post_crops"], h1["gt"], h1["own_status"], h1["top1_hypo"], h1["top1_correct"], h1["rank_first_correct"], h1["verdict"]),
                         ("3", "2", "own_wrong", "9", "0", "2", "same"))
        self.assertEqual((h2["n_post_crops"], h2["gt"], h2["top1_hypo"], h2["top1_correct"], h2["rank_first_correct"], h2["verdict"]),
                         ("3", "1", "1", "1", "1", "CORRECTED"))
        self.assertEqual((r[("p2", "4")]["own_status"], r[("p2", "4")]["verdict"], r[("p2", "3")]["own_status"]), ("own_absent", "CORRECTED", "own_correct"))
        # h3: post crops r3 (GT 8) and r4 (GT 7) tie, GT "7"; their mean (.5,0,.5) is closer to h5 (.707) than to h3 (.5): top-1 wrong, tracker right
        self.assertEqual((r[("p2", "3")]["gt"], r[("p2", "3")]["top1_hypo"], r[("p2", "3")]["verdict"]), ("7", "5", "HARMED"))
        tl = self.inv["track_level"]["both"]
        self.assertEqual((tl["n"], tl["scored"], tl["own_correct"], tl["top1_correct"], tl["corrected"], tl["harmed"]), (4, 4, 1, 2, 2, 1))

    def test_set_video_and_skipped_problems(self):
        r = self.inv
        self.assertEqual(r["per_set_videos"], {"validation": 1, "test": 1})
        v = {x["video_id"]: x for x in r["videos"]}
        self.assertEqual((v["v1"]["both"]["n_scored"], v["v2"]["both"]["n_scored"]), (4, 4))
        st = {x["problem_id"]: x for x in r["problem_status"]}
        self.assertEqual(sorted(st), ["p1", "p2", "p5", "p6"])                                       # miss_cov and a switch without frame are not problems here
        self.assertEqual(st["p1"]["reason"], "")
        self.assertIn("no gallery track", st["p5"]["reason"])
        self.assertIn("no post-event crop", st["p6"]["reason"])
        self.assertEqual((st["p1"]["n_gallery_tracks"], st["p2"]["n_gallery_tracks"]), (3, 2))
        rep = (self.tmp / "inv" / "report.md").read_text(encoding="utf-8")
        self.assertIn("## Problems: 4 evaluated or skipped, 2 skipped", rep)
        ps = rows_of(self.tmp / "inv" / "per_set.csv", set="validation", type="swap", variant="mean", gate="none")[0]
        self.assertEqual((ps["n_scored"], ps["corrected"]), ("4", "2"))
        pv = rows_of(self.tmp / "inv" / "per_video.csv", video="v2", type="switch", variant="mean", gate="none")[0]
        self.assertEqual((pv["set"], pv["corrected"], pv["own_absent"]), ("test", "3", "2"))
        tot = rows_of(self.tmp / "inv" / "per_set.csv", set="total", type="both", variant="mean", gate="none")[0]
        self.assertEqual((tot["n_scored"], tot["corrected"]), ("8", "5"))

    def test_outputs_headline_and_refusal(self):
        for f in ("report.md", "per_query.csv", "per_problem.csv", "per_video.csv", "per_set.csv", "threshold.csv", "metrics.json", "config.yaml",
                  "plots/corrections_by_type.png", "plots/top1_vs_offset.png", "plots/top1_by_variant.png", "plots/net_vs_threshold.png",
                  "plots/per_video.png"):
            self.assertTrue((self.tmp / "inv" / f).is_file(), f)
        self.assertEqual((self.tmp / "inv" / "plots" / "per_video.png").read_bytes()[:4], b"\x89PNG")
        self.assertFalse((self.tmp / "all" / "plots").exists())
        self.assertEqual(rv.headline(self.inv), "tracker_acc=0.1250 tracker_acc_linked=0.1667 own_correct/wrong/absent=1/5/2 reid_top1=0.7500 corrected=5 harmed=0 "
                         "false_link=0 net=+5 net_with_false_links=+5 n_scored=8 (queries 10)")
        self.assertEqual(json.loads((self.tmp / "inv" / "metrics.json").read_text())["summary"]["both"]["mean"]["none"]["corrected"], 5)
        with self.assertRaises(SystemExit):
            rv.run(self.data, self.tdir, self.tmp / "inv")
        self.assertRegex(self.err, r"\[recovery\] v1 \(validation\): 3 problems, 6 queries, 4 scored")
        self.assertRegex(self.err, r"WARNING v2: median own-track speed 300.0 m/s > gate speed 40 m/s")

    def test_video_without_template_and_report_content(self):
        emb = write_video(self.data, "v3", spec_tracks(SPEC2), PROBLEMS2, with_images=False)
        try:
            res = self.go("o3")
            self.assertEqual(res["videos_skipped"], ["v3"])
        finally:
            shutil.rmtree(self.data / "videos" / "v3")
        r = (self.tmp / "inv" / "report.md").read_text(encoding="utf-8")
        self.assertIn("| swap | 6 | 4 | 0 | 4 | 0 | 0.0% (n=4) | 0.0% (n=4) | 50.0% (n=4) | 100.0% | 1.5000 | 2 | 0 | +2 | 50.0% (n=4) | n/a (n=0) |", r)
        self.assertIn("| own wrong | 2 | 2 | 4 |", r)
        self.assertIn("## Threshold", r)


class WideLayoutTest(unittest.TestCase):
    """Pure layout of a gallery of n tracks (random embeddings): columns, marks over the whole gallery, status text, parts, geometry."""

    def wide(self, n, seed=0, n_rows=3):
        rng = np.random.RandomState(seed)
        by, U = {}, {}
        for h in range(1, n + 1):
            for f in range(5, 9):
                ident = None if (h == 4 and f == 5) else str(1 + h % 3)
                c = cr(f, ident, h, (h, 0), uid=f"h{h}f{f}")
                by.setdefault(h, []).append(c)
                U[c.crop_uid] = rv.unit(rng.randn(8))
        by = frames_of(*by.values())
        post = []
        for h in (1, 2):
            for f in range(10, 10 + n_rows):
                c = cr(f, str(1 + (h + 1) % 3), h, (h, 0), uid=f"p{h}f{f}")
                post.append(c)
                U[c.crop_uid] = rv.unit(rng.randn(8))
        tracks = rv.build_tracks(by, 10, 60, 3, 2)
        gal = rv.Gallery(tracks, U)
        blocks = []
        for h in (1, 2):
            rows = []
            for q in [c for c in post if c.hypo == h]:
                res = rv.evaluate(gal, U[q.crop_uid], q.identity, q.hypo, q.frame, q.position, 30.0, 3.0, 40.0)
                r = res[("mean", "none")]
                rows.append({"crop": q, "offset": q.frame - 10, "gt": q.identity, "status": res["status"], "scored": res["scored"],
                             "why": "no GT", "top1": r["top"], "top1_correct": r["top1_correct"], "rank": r["rank"], "verdict": rv.verdict(res),
                             "scores": res["scores"], "correct": res["correct"], "own": res["own"]})
            blocks.append({"hypo": h, "title": f"h={h}", "rows": rows})
        prob = {"problem_id": "w", "type": "swap", "frame": 10, "hypo_ids": [1, 2], "gt_ids": [1, 2]}
        params = {"queries": "involved", "offset": 0, "post": 10, "window": 60, "parts": 3, "per_part": 2}
        return rs.sheet_layout(prob, tracks, blocks, "v1", "m", params), tracks, gal

    def test_columns_marks_and_status_text(self):
        lay, tracks, gal = self.wide(5)
        self.assertEqual([g["label"] for g in lay["gallery"]], [f"h={h}" for h in range(1, 6)])
        self.assertEqual([g["involved"] for g in lay["gallery"]], [True, True, False, False, False])
        self.assertEqual(lay["gallery"][3]["label2"], "GT=2 (100%)")                                    # h4: 4 crops, one without GT (not in the purity)
        self.assertEqual(len(lay["parts"]), 1)
        self.assertEqual(lay["max_parts"], 3)
        for b in lay["blocks"]:
            for r in b["rows"]:
                cells = r["cells"]
                self.assertEqual(sum(c["top1"] for c in cells), 1)
                self.assertEqual(sum(c["own"] for c in cells), 1)
                mean = np.array([c["score"] for c in cells])
                self.assertEqual(int(np.argmax(mean)), r["marks"]["top1"])
                kinds = [c["kind"] for c in cells]
                for j, t in enumerate(tracks):
                    self.assertEqual(kinds[j], "pos" if t.identity == r["gt"] else "neg")
                self.assertEqual([c["bold_red"] for c in cells], [c["top1"] and c["kind"] == "neg" for c in cells])
                for j, c in enumerate(cells):
                    self.assertEqual(c["parts"], tuple(float(r["scores"][v][j]) for v in ("start", "mid", "end")))
                lines = rs.row_lines(lay, r, 0)
                self.assertEqual(lines[:2], [f"h={r['crop'].hypo} GT={r['gt']}", f"frame {r['crop'].frame} (offset +{r['offset']})"])
                self.assertIn(f"tracker: {r['status'].replace('_', ' ')}", lines)
                self.assertIn(f"re-ID top-1: {'correct' if r['top1_correct'] else 'wrong'}", lines)
                self.assertIn(f"verdict: {r['verdict']}", lines)
                self.assertEqual(len(lines), 6)

    def test_unscored_row_and_missing_gt_marks(self):
        lay, tracks, _ = self.wide(4)
        r = lay["blocks"][0]["rows"][0]
        r2 = {**r, "gt": None, "scored": False, "status": "own_absent", "cells": [{**c, "kind": "unk"} for c in r["cells"]]}
        lines = rs.row_lines(lay, r2, 0)
        self.assertEqual(lines[2:], ["tracker: own absent", "not scored: no GT"])
        self.assertEqual(rs.part_letters(3, 0) + rs.part_letters(3, 1) + rs.part_letters(3, 2), "sme")
        self.assertEqual([rs.part_letters(2, i) for i in (0, 1)], ["s", "me"])                       # 2 parts: mid = part 2 (n // 2)
        self.assertEqual(rs.part_letters(1, 0), "sme")
        self.assertEqual(rs.part_letters(4, 3), "e")
        self.assertEqual(rs.part_letters(5, 1), "2")

    def test_parts_and_ordering_for_wide_galleries(self):
        for n, parts in ((16, 1), (17, 2), (35, 3)):
            lay, _, _ = self.wide(n)
            self.assertEqual(len(lay["parts"]), parts, n)
            self.assertEqual(sorted(c for p in lay["parts"] for c in p["cols"]), list(range(n)))
            self.assertEqual([len(p["cols"]) for p in lay["parts"]], [16] * (parts - 1) + [n - 16 * (parts - 1)])
            self.assertGreaterEqual(lay["tile"], ls.MIN_TILE)
            if parts > 1:
                self.assertEqual(lay["parts"][0]["cols"][:2], [0, 1])                                  # involved first
                best = np.max([[c["score"] for c in r["cells"]] for b in lay["blocks"] for r in b["rows"]], axis=0)
                rest = lay["order"][2:]
                self.assertEqual([round(float(best[j]), 6) for j in rest], sorted((round(float(best[j]), 6) for j in rest), reverse=True))
                self.assertEqual(lay["parts"][1]["text"], f"part 2/{parts}, columns 17-{min(32, n)} of {n}")
                for k, part in enumerate(lay["parts"]):
                    for b in lay["blocks"]:
                        for r in b["rows"]:
                            others = [l for l in rs.row_lines(lay, r, k) if " in p" in l]
                            want = [key for key in ("top1", "first_correct") if r["marks"][key] is not None and r["marks"][key] not in part["cols"]]
                            self.assertEqual(len(others) > 0, bool(want), (n, k))

    def test_no_text_overlaps_and_everything_is_inside_at_any_gallery_size(self):
        for n in (5, 16, 17, 35):
            lay, _, _ = self.wide(n)
            for k in range(len(lay["parts"])):
                g = rs.sheet_geometry(lay, k, ctx_h=200)
                tile = g["tile"]
                self.assertGreaterEqual(tile, 80)
                boxes = [t["box"] for t in g["texts"]]
                rects = [(c["x"] - 1, c["y"] - 1, c["x"] + tile + 1, c["y"] + tile + 1) for c in g["rows"]] + \
                        [(x - 1, y - 1, x + g["thumb"] + 1, y + g["thumb"] + 1) for c in g["col_tiles"] for x, y in c["thumbs"]] + \
                        [(0, g["ctx_y"], g["W"], g["ctx_y"] + 200)]
                for i, a in enumerate(boxes):
                    self.assertTrue(0 <= a[0] and a[2] <= g["W"] and 0 <= a[1] and a[3] <= g["H"], (n, k, g["texts"][i]["text"], a))
                    for b in boxes[i + 1:]:
                        self.assertFalse(ls.boxes_overlap(a, b), (n, k, g["texts"][i]["text"], a, b))
                    for rc in rects:
                        self.assertFalse(ls.boxes_overlap(a, rc), (n, k, g["texts"][i]["text"], a, rc))
                for ce in g["cells"]:
                    inside = [t["box"] for t in g["texts"] if ce["x"] <= t["x"] < ce["x"] + tile and ce["y"] <= t["y"] - 3 < ce["y"] + tile]
                    for bx in inside:
                        self.assertTrue(ce["x"] <= bx[0] and bx[2] <= ce["x"] + tile and ce["y"] <= bx[1] and bx[3] <= ce["y"] + tile, (n, bx))
                self.assertGreaterEqual(g["row_h"], ls.LINE * max(len(rs.row_lines(lay, r, k)) for b in lay["blocks"] for r in b["rows"]))


class SheetsTest(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.vdir, cls.adir = cls.tmp / "videos", cls.tmp / "ann"
        cls.vdir.mkdir()
        cls.adir.mkdir()
        wr = cv2.VideoWriter(str(cls.vdir / "v1.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
        for i in range(14):
            wr.write(np.full((240, 320, 3), 10 * i, np.uint8))
        wr.release()
        (cls.adir / "v1.xml").write_text('<annotations><track id="7" label="car"><box frame="10" outside="0" occluded="0" xtl="100" ytl="100" '
                                         'xbr="150" ybr="160"/></track></annotations>', encoding="utf-8")

    def test_sheets_index_counts_and_context_panel(self):
        res = self.go("sh", sheets=True, videos_dir=self.vdir, annotation_dir=self.adir, sheet_queries=2)
        d = self.tmp / "sh" / "sheets"
        self.assertEqual(sorted(p.name for p in d.glob("*/*.jpg")), ["p1.jpg", "p2.jpg"])
        img = cv2.imread(str(d / "v1" / "p1.jpg"))
        self.assertIsNotNone(img)
        self.assertGreater(img.shape[0], 400)
        md = (d / "v1" / "index.md").read_text(encoding="utf-8")
        self.assertIn("| [p1](p1.jpg) | swap | 10 | [1, 2] | [1, 2] | 6 | 4 | 0 | 2 | 2 | 0 | 3 | - |", md)         # counts over ALL post crops, not only the rows
        self.assertNotIn("context panel", md)                                                          # v1 has its video and annotation
        md2 = (d / "v2" / "index.md").read_text(encoding="utf-8")
        self.assertIn("| [p2](p2.jpg) | switch | 10 | [3, 4] | [7] | 4 | 4 | 1 | 4 | 3 | 0 | 2 | - |", md2)
        self.assertIn("no video file for v2", md2)                                                      # a video without video file: a note, the sheet still exists
        self.assertEqual(res["sheets"]["n"], 2)
        self.assertEqual(res["sheets"]["videos"]["v2"]["n"], 1)

    def test_max_sheets_and_no_sheets_and_row_cap(self):
        res = self.go("sh2", sheets=True, max_sheets=1)
        self.assertEqual((res["sheets"]["n"], res["sheets"]["dropped"]), (1, 1))
        self.assertEqual(len(list((self.tmp / "sh2" / "sheets").glob("*/*.jpg"))), 1)
        self.assertIn("1 dropped", (self.tmp / "sh2" / "report.md").read_text(encoding="utf-8") + "1 dropped")
        res = self.go("sh3", sheets=False)
        self.assertFalse((self.tmp / "sh3" / "sheets").exists())
        self.assertFalse(res["sheets"]["enabled"])


if __name__ == "__main__":
    unittest.main()
