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

Distance factor (box centres in px; every box is 20 x 20 so box = (cx - 10, cy - 10, 20, 20); the last history crop of a track is its box in the
gallery): v1 last crops a9 (h1) at (100,100), b9 (h2) at (300,100), z9 (h9) at (500,100); queries q1 (290,100) q2 (280,100) q3 (110,100) q4 (120,100)
q5 q6 (500,100) q7 (130,100) q8 (300,100). Gap = frame - 9. d_px (h1 / h2 / h9): q1 190 / 10 / 210, q2 180 / 20 / 220, q3 10 / 190 / 390, q4 20 / 180 / 380.
  fused = cosine - lambda * d_px / 100, correct track: q1 h2, q2 h2, q3 h1, q4 h1.
  lambda 0 = cosine: q1 ok, q2 wrong (h9 1.0), q3 ok, q4 wrong                          -> 2 of 4
  lambda .05: q2 h2 .8 - .01 = .79 < h9 1.0 - .11 = .89 wrong; q4 h1 .447 - .01 = .437 > h9 .6 - .19 = .41 ok -> 3 of 4
  lambda 1: q2 h2 .8 - .2 = .6 > h9 1.0 - 2.2 ok; q4 h1 .447 - .2 = .247 > h9 .6 - 3.8 ok            -> 4 of 4 (lambda 8 too; `dist` too: nearest track)
  Cosine margins (best correct - best wrong): q1 1.0 - .8 = +.2, q2 .8 - 1.0 = -.2.
v2 last crops c9 (h3) at (100,300), d9 (h5) at (600,300); queries r1 r2 (100,300), r3 (600,300), r4 (500,300). r4 (GT 7, E0, own h3 correct): d 400 to h3, 100 to h5:
  h3 .707 - 4 lambda against h5 0 - lambda: h3 wins only below lambda .236; so lambda 0 / .05: corrected 3 harmed 0 net +3; lambda 1 / 8 and `dist`: corrected 3, harmed 1, net +2.
lambda* on the validation video v1: nets 2 / 3 / 4 / 4 for 0 / .05 / 1 / 8: lambda* = 1 (the tie 1 and 8 goes to the smaller). Test set (v2) with lambda* = 1: net +2 although
lambda 0 would give +3 there (chosen on validation, not on test).
Outcome classes (involved queries, headline): q1 q3 r1 r2 r3 corrected, q2 q4 not corrected: wrong rank (rank 2), r4 both right, q7 no candidate (gt missing), q8 no candidate
(identity not in history); fused lambda 1: q1..q4 r1 r2 r3 corrected (7), r4 harmed, q7 q8 no candidate.
Problem outcomes (track-level queries): headline p1 = h1 (top-1 h9 wrong) + h2 (corrected): partly correctable; p2 = h4 (corrected) + h3 (own correct, harmed): fully correctable;
fused lambda 1: p1 fully (both queries put right), p2 fully; upper bound 100 % (every problem has a correct track in its gallery).
"""
import contextlib
import io
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

import pandas as pd
import yaml

from problem_extractor import correctability as cb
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


def cr(frame, ident=None, hypo=1, pos=None, uid=None, bbox=(0, 0, 1, 1), vis=None):
    uid = uid or f"u{hypo}_{frame}"
    return Crop(uid, Path(uid), frame, hypo, ident, bbox, pos, None, None if vis is None else bin(vis).count("1"), None, vis)


CENTRES = {"a9": (100, 100), "b9": (300, 100), "z9": (500, 100), "q1": (290, 100), "q2": (280, 100), "q3": (110, 100), "q4": (120, 100), "q5": (500, 100),
           "q6": (500, 100), "q7": (130, 100), "q8": (300, 100), "c9": (100, 300), "d9": (600, 300), "r1": (100, 300), "r2": (100, 300), "r3": (600, 300),
           "r4": (500, 300)}
LAMS = (0.0, 0.05, 1.0, 8.0)


def boxed(spec):
    """spec_tracks with the 20 x 20 boxes of CENTRES (the other crops keep the default box)."""
    tracks = spec_tracks(spec)
    for _, items in tracks.values():
        for c, _e in items:
            name = Path(c["crop_file"]).stem
            if name in CENTRES:
                c["bbox"] = [CENTRES[name][0] - 10, CENTRES[name][1] - 10, 20, 20]
    return tracks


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
        emb = write_video(cls.data, "v1", boxed(SPEC1), PROBLEMS1, with_images=True)
        write_templates(cls.data, cls.tdir, "v1", emb, split="validation")
        emb = write_video(cls.data, "v2", boxed(SPEC2), PROBLEMS2, with_images=True)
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
            cls.inv = rv.run(cls.data, cls.tdir, cls.tmp / "inv", sheets=False, lambdas=LAMS)
            cls.all = rv.run(cls.data, cls.tdir, cls.tmp / "all", queries="all", sheets=False, make_plots=False, lambdas=LAMS)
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
        g = self.m(self.inv, "swap", "mean", "gated")
        self.assertEqual((g["n_scored"], round(g["top1"] * 4), g["mean_rank"], g["n_ranked"]), (4, 3, 1.0, 3))   # q3: every track out = a miss
        rows = {(r["frame"], r["hypo"]): r for r in csv_rows(self.tmp / "inv" / "per_query.csv") if r["video"] == "v1"}
        self.assertEqual([rows[k]["top1_correct_gated"] for k in (("10", "1"), ("11", "1"), ("10", "2"), ("11", "2"))], ["1", "1", "0", "1"])
        self.assertEqual(rows[("10", "2")]["rank_first_correct_gated"], "")
        self.assertEqual(rows[("11", "1")]["rank_first_correct_gated"], "1")                         # h9 (20 m) out: h2 is first
        self.assertEqual(rv.verdict({"scored": True, "status": "own_wrong", (rv.HEAD, "gated"): {"top1_correct": True}}, gate="gated"), "CORRECTED")

    def test_gate_distance_and_unknown_positions(self):
        t = [SimpleNamespace(hypo=1, identity="1", purity=1.0, mixed=False, tied=("1",), last=cr(9, pos=(0, 0)), parts=[[cr(9)]]),
             SimpleNamespace(hypo=2, identity="2", purity=1.0, mixed=False, tied=("2",), last=cr(9, pos=None), parts=[[cr(9)]])]
        U = {"u1_9": np.array([1, 0, 0], np.float32)}
        gal = rv.Gallery(t, U)
        for pos, want in (((4.3, 0), True), ((4.4, 0), False), (None, True)):                      # 3 + 40 * 1 / 30 = 4.333 m one frame later
            r = rv.evaluate(gal, np.array([1, 0, 0], np.float32), "1", 1, 10, pos, 30.0, 3.0, 40.0)
            self.assertEqual(r[("mean", "gated")]["top1_correct"], want, pos)
            self.assertIn(1, list(r[("mean", "gated")]["order"]))                                     # the unknown position (h2) is never gated
        r = rv.evaluate(gal, np.array([1, 0, 0], np.float32), "1", 1, 10, (50, 0), 30.0, 3.0, 40.0)
        self.assertEqual(list(r[("mean", "gated")]["order"]), [1])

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
        for f in ("report.md", "per_query.csv", "per_problem.csv", "gallery.csv", "per_video.csv", "per_set.csv", "threshold.csv", "threshold_fused.csv",
                  "metrics.json", "config.yaml", "plots/corrections_by_type.png", "plots/top1_vs_offset.png", "plots/top1_by_variant.png",
                  "plots/net_vs_threshold.png", "plots/net_vs_threshold_fused.png", "plots/lambda_sweep.png", "plots/per_video.png"):
            self.assertTrue((self.tmp / "inv" / f).is_file(), f)
        self.assertEqual((self.tmp / "inv" / "plots" / "per_video.png").read_bytes()[:4], b"\x89PNG")
        self.assertFalse((self.tmp / "all" / "plots").exists())
        want = ("[post_query] problems, all videos: n=2 fully_corrected=1 partly_corrected=1 not_corrected=0 harmed=0 no_tracker_error=0 no_candidate=0 "
                "upper_bound=100.0% achieved=50.0% (of 2 with a tracker error and a candidate; incl. partly 100.0%)\n"
                "problems, test videos: n=1 fully_corrected=1 partly_corrected=0 not_corrected=0 harmed=0 no_tracker_error=0 no_candidate=0 "
                "upper_bound=100.0% achieved=100.0% (of 1 with a tracker error and a candidate; incl. partly 100.0%)\n"
                "problems, all videos, swap: n=1 fully_corrected=0 partly_corrected=1 not_corrected=0 harmed=0 no_tracker_error=0 no_candidate=0 "
                "upper_bound=100.0% achieved=0.0% (of 1 with a tracker error and a candidate; incl. partly 100.0%)\n"
                "problems, all videos, switch: n=1 fully_corrected=1 partly_corrected=0 not_corrected=0 harmed=0 no_tracker_error=0 no_candidate=0 "
                "upper_bound=100.0% achieved=100.0% (of 1 with a tracker error and a candidate; incl. partly 100.0%)\n"
                "problems, fused lambda*=1, test videos: n=1 fully_corrected=1 partly_corrected=0 not_corrected=0 harmed=0 no_tracker_error=0 no_candidate=0 "
                "upper_bound=100.0% achieved=100.0% (of 1 with a tracker error and a candidate; incl. partly 100.0%)\n"
                "tracker_acc=0.1250 tracker_acc_linked=0.1667 own_correct/wrong/absent=1/5/2 reid_top1=0.7500 corrected=5 harmed=0 "
                "false_link=0 net=+5 net_with_false_links=+5 n_scored=8 (queries 10)\n"
                "lambda*=1 (chosen on validation) fused, test videos: top1=0.7500 corrected=3 harmed=1 net=+2 (n_scored=4); "
                "all videos, in-sample for lambda*: top1=0.8750 corrected=7 harmed=1 net=+6 (n_scored=8)\n"
                "outcomes (reid): corrected=5 harmed=0 not_corrected=2 no_candidate=2 both_right=1")
        self.assertEqual(rv.headline(self.inv), want)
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

    def test_report_states_the_a_items(self):
        r = (self.tmp / "inv" / "report.md").read_text(encoding="utf-8")
        self.assertIn("10 unique query crops in 10 (problem, crop) rows", r)
        self.assertIn("Selection bias", r)
        self.assertIn("own wrong (wrong link)", r)
        self.assertIn("tracker accuracy, linked tracks", r)
        self.assertIn("### clean queries", r)
        self.assertIn("Unscored both queries: 2 (no GT 1; GT given but no correct track in the gallery 1:", r)


class DistanceFactorTest(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        with contextlib.redirect_stderr(io.StringIO()):
            cls.inv = rv.run(cls.data, cls.tdir, cls.tmp / "inv", sheets=False, lambdas=LAMS)
            cls.off = rv.run(cls.data, cls.tdir, cls.tmp / "off", sheets=False, make_plots=False, distance_factor=False)

    def q(self, name="inv"):
        return {(r["video"], r["frame"], r["hypo"]): r for r in csv_rows(self.tmp / name / "per_query.csv")}

    def test_d_px_gap_and_correct_track_columns(self):
        q = self.q()
        r1, r2 = q[("v1", "10", "1")], q[("v1", "11", "1")]
        self.assertEqual([float(r1[k]) for k in ("d_px_top1", "gap_top1", "d_px_correct", "gap_correct", "d_px_own")], [10.0, 1.0, 10.0, 1.0, 190.0])
        self.assertEqual((r1["top1_hypo"], r1["correct_hypo"]), ("2", "2"))
        # q2: headline top-1 is h9 (220 px, gap 2), the correct track is h2 (20 px)
        self.assertEqual([float(r2[k]) for k in ("d_px_top1", "gap_top1", "d_px_correct", "gap_correct", "d_px_own")], [220.0, 2.0, 20.0, 2.0, 180.0])
        self.assertEqual((r2["top1_hypo"], r2["correct_hypo"]), ("9", "2"))
        self.assertAlmostEqual(float(r1["cos_margin"]), 0.2, places=5)
        self.assertAlmostEqual(float(r2["cos_margin"]), -0.2, places=5)
        self.assertAlmostEqual(float(r1["cos_best_correct"]), 1.0, places=5)

    def test_track_history_columns_in_the_three_csv_files(self):
        q = self.q()
        r = q[("v1", "11", "1")]                                                  # q2: top-1 h9 (one crop, frame 9), the correct track h2 and the own track h1 (frames 7, 8, 9)
        self.assertEqual((r["n_correct"], r["correct_hypos"], r["correct_hypo"]), ("1", "2", "2"))
        self.assertEqual([r[f"top1_{k}"] for k in rv.TRACK_KEYS], ["9", "9", "1", "sme:9"])        # one crop = one part: its letters are s m e
        self.assertEqual([r[f"correct_{k}"] for k in rv.TRACK_KEYS], ["7", "9", "1;1;1", "s:7|m:8|e:9"])
        self.assertEqual([r[f"own_{k}"] for k in rv.TRACK_KEYS], ["7", "9", "1;1;1", "s:7|m:8|e:9"])
        self.assertEqual((r["gap_top1"], r["gap_correct"], r["gap_own"]), ("2.0", "2.0", "2.0"))     # frame 11 - last frame 9
        self.assertEqual(q[("v1", "12", "2")]["correct_hypos"], "")                                     # q7: no correct track
        self.assertEqual([q[("v1", "12", "2")][f"correct_{k}"] for k in rv.TRACK_KEYS], [""] * 4)
        a = q[("v2", "10", "4")]                                                  # r1: own absent (no own history), correct h3 (frames 8, 9: two parts of one crop, letters s and me)
        self.assertEqual([a[f"own_{k}"] for k in rv.TRACK_KEYS], [""] * 4)
        self.assertEqual([a[f"correct_{k}"] for k in rv.TRACK_KEYS], ["8", "9", "1;1", "s:8|me:9"])
        g = {(x["video"], x["problem_id"], x["hypo"]): x for x in csv_rows(self.tmp / "inv" / "gallery.csv")}
        self.assertEqual([g[("v2", "p2", "3")][k] for k in ("first_frame", "last_frame", "window_parts", "sampled_frames", "crops_per_part")],
                         ["8", "9", "1;1", "s:8|me:9", "1;1"])
        p = {(x["problem_id"], x["hypo"]): x for x in csv_rows(self.tmp / "inv" / "per_problem.csv")}[("p1", "1")]       # track-level: first post crop q1 at (290, 100), frame 10
        self.assertEqual((p["correct_hypo"], p["d_px_correct"], p["gap_correct"], p["d_px_top1"], p["gap_top1"]), ("2", "10.0", "1.0", "210.0", "1.0"))
        self.assertEqual([p[f"top1_{k}"] for k in rv.TRACK_KEYS], ["9", "9", "1", "sme:9"])
        t = rv.build_tracks(frames_of([cr(f, "1", 1) for f in range(1, 13)]), 13, 60, 3, 2)[0]
        self.assertEqual((t.part_sizes, t.window_parts, t.first_frame, t.last_frame, t.sampled_frames), ([4, 4, 4], "4;4;4", 1, 12, "s:1;4|m:5;8|e:9;12"))

    def test_factor_columns(self):
        q = self.q()
        r = q[("v1", "10", "1")]
        self.assertEqual((r["box_h"], r["box_area"], r["n_gallery"], r["correct_purity"], r["correct_mixed"]), ("20", "400", "3", "1.0", "0"))
        self.assertEqual((r["occluded"], r["n_visible"], r["distance_m"]), ("", "", ""))               # q1 has no reliable position: distance unknown
        self.assertEqual(q[("v1", "11", "1")]["distance_m"], "10.0")                                   # q2 has one
        self.assertEqual(q[("v1", "12", "2")]["cos_margin"], "")                                       # q7: no correct track: no margin, no correct columns
        self.assertEqual((q[("v1", "12", "2")]["no_candidate_reason"], q[("v1", "12", "1")]["no_candidate_reason"]),
                         ("gt missing", "identity not in history"))
        self.assertEqual(q[("v1", "10", "1")]["query_crop_uid"], "v1/crops/q1.jpg")

    def test_dist_and_fused_variants(self):
        for variant, want_top1 in (("mean", 2), ("fused0", 2), ("fused0.05", 3), ("fused1", 4), ("fused8", 4), ("dist", 4)):
            m = self.m(self.inv, "swap", variant)
            self.assertEqual((m["n_scored"], round(m["top1"] * 4)), (4, want_top1), variant)
        for variant, want in (("mean", (3, 0)), ("fused0", (3, 0)), ("fused0.05", (3, 0)), ("fused1", (3, 1)), ("fused8", (3, 1)), ("dist", (3, 1))):
            m = self.m(self.inv, "switch", variant)
            self.assertEqual((m["corrected"], m["harmed"]), want, variant)
        # lambda = 0 is the cosine variant: same counters, same ranks in every row
        self.assertEqual(self.inv["summary"]["both"]["fused0"], self.inv["summary"]["both"]["mean"])
        rows = csv_rows(self.tmp / "inv" / "per_query.csv")
        self.assertEqual([r["rank_fused0"] for r in rows], [r["rank_mean"] for r in rows])
        self.assertEqual([r["top1_hypo_fused0"] for r in rows], [r["top1_hypo_mean"] for r in rows])
        q = self.q()
        self.assertEqual((q[("v1", "11", "1")]["top1_hypo_dist"], q[("v1", "11", "1")]["top1_hypo_fused0.05"], q[("v1", "11", "1")]["top1_hypo_fused1"]),
                         ("2", "9", "2"))
        self.assertAlmostEqual(float(q[("v1", "11", "1")]["score_top1_fused1"]), 0.6, places=5)         # q2: h2 .8 - 20 / 100
        self.assertAlmostEqual(float(q[("v1", "11", "1")]["score_top1_dist"]), -20.0, places=4)
        self.assertEqual(q[("v1", "11", "1")]["rank_fused0.05"], "2")

    def test_lambda_chosen_on_validation_applied_to_test(self):
        lc = self.inv["lambda_choice"]
        self.assertEqual((lc["lambda"], lc["basis"], lc["in_sample"]), (1.0, "validation", False))
        self.assertEqual(lc["net_by_lambda"], {"0": 2, "0.05": 3, "1": 4, "8": 4})
        test = {l: int(rows_of(self.tmp / "inv" / "per_set.csv", set="test", type="both", variant=rv.fused_name(l), gate="none", subset="all")[0]["net"]) for l in LAMS}
        self.assertEqual(test, {0.0: 3, 0.05: 3, 1.0: 2, 8.0: 2})                                      # on the test video lambda 0 would be better; lambda* is not retuned
        r = (self.tmp / "inv" / "report.md").read_text(encoding="utf-8")
        self.assertIn("**lambda* = 1**", r)
        self.assertIn("| fused (lambda*=1) | 4 | 75.0% (n=4) | 3 | 1 | +2 |", r)                     # the test table: 4 scored, top-1 3 of 4 (r4 wrong), corrected 3, harmed 1
        self.assertIn("| 0 (= cosine) | 4 | 50.0% (n=4) | +2 |", r)
        self.assertIn("| 1 * |", r)
        self.assertIn("## Distance factor: matching variants", r)

    def test_headline_fused_numbers_are_test_numbers_and_all_videos_are_labelled_in_sample(self):
        lines = rv.headline(self.inv).split("\n")
        lam_line = next(x for x in lines if x.startswith("lambda*="))
        self.assertIn("lambda*=1 (chosen on validation) fused, test videos: top1=0.7500 corrected=3 harmed=1 net=+2 (n_scored=4); "
                      "all videos, in-sample for lambda*: top1=", lam_line)
        self.assertIn("corrected=7 harmed=1 net=+6 (n_scored=8)", lam_line)                          # all videos: the threshold row "none" of test_threshold_for_fused
        self.assertEqual((self.inv["lambda_choice"]["test"]["net"], self.inv["lambda_choice"]["all"]["net"]), (2, 6))

    def test_every_report_section_over_all_videos_says_in_sample(self):
        r = (self.tmp / "inv" / "report.md").read_text(encoding="utf-8")
        heads = {x for x in r.split("\n") if x.startswith("## ")}
        for start in ("## Per frame offset", "## Per video", "## Threshold for fused"):
            self.assertTrue(any(h.startswith(start) and "in-sample for lambda*" in h for h in heads), start)
        self.assertIn("include the validation videos lambda* was chosen on", r)
        self.assertEqual({row["basis"] for row in csv_rows(self.tmp / "inv" / "threshold_fused.csv")}, {"all videos, in-sample for lambda*"})

    def test_threshold_for_fused(self):
        thr = self.inv["threshold_fused"]["both"]
        self.assertEqual(thr[0]["threshold"], None)
        self.assertEqual((thr[0]["n_scored"], thr[0]["corrected"], thr[0]["harmed"], thr[0]["net"]), (8, 7, 1, 6))
        self.assertEqual(len(thr), 22)
        self.assertGreater(thr[-1]["overridden"], 0)                                                  # the last threshold is the best top-1 score: it is still reached
        self.assertLess(thr[1]["threshold"], thr[-1]["threshold"])
        self.assertTrue((self.tmp / "inv" / "threshold_fused.csv").is_file())

    def test_no_distance_factor_skips_part_b(self):
        self.assertIsNone(self.off["lambda_choice"])
        self.assertNotIn("fused0.05", self.off["summary"]["both"])
        self.assertNotIn("threshold_fused", self.off)
        self.assertNotIn("dist", self.off["summary"]["both"])
        self.assertFalse((self.tmp / "off" / "threshold_fused.csv").exists())
        r = (self.tmp / "off" / "report.md").read_text(encoding="utf-8")
        self.assertNotIn("## Distance factor", r)
        self.assertEqual(self.m(self.off)["corrected"], 5)
        self.assertNotIn("fused", rv.headline(self.off))
        self.assertTrue((self.tmp / "off" / "correctability" / "correctability.csv").is_file())          # correctability stays, headline variant only
        self.assertFalse((self.tmp / "off" / "correctability" / "plots").exists())                       # make_plots False
        with self.assertRaises(SystemExit):
            self.go("bad1", lambdas=(1.0, 1.0))
        with self.assertRaises(SystemExit):
            self.go("bad2", lambdas=(-1.0,))


class FusedRankingTest(unittest.TestCase):
    """Two tracks: h1 (GT 1, last box centre (0,0), cosine 1.0 to the query) and h2 (GT 2, last box centre (250,0), cosine .6); the query box centre is (300,0), GT 2.
    d_px: h1 300, h2 50. dist ranks h2 first. fused (scale 100): lambda 0 -> h1 1.0, h2 .6; lambda .1 -> h1 .7, h2 .55 (h1); lambda 1 -> h1 -2, h2 .1 (h2); lambda 8 -> h2.
    Scale 50: lambda .1 -> h1 1 - .6 = .4, h2 .6 - .1 = .5 (h2)."""

    def setUp(self):
        t = [SimpleNamespace(hypo=1, identity="1", purity=1.0, mixed=False, tied=("1",), ids=frozenset("1"), last=cr(9, hypo=1, bbox=(-10, -10, 20, 20)),
                             parts=[[cr(9, hypo=1)]]),
             SimpleNamespace(hypo=2, identity="2", purity=1.0, mixed=False, tied=("2",), ids=frozenset("2"), last=cr(9, hypo=2, bbox=(240, -10, 20, 20)),
                             parts=[[cr(9, hypo=2)]])]
        self.gal = rv.Gallery(t, {"u1_9": np.array([1, 0, 0], np.float32), "u2_9": np.array([.6, .8, 0], np.float32)})

    def top(self, variant, lambdas=(0.0, 0.1, 1.0, 8.0), scale=100.0):
        r = rv.evaluate(self.gal, np.array([1, 0, 0], np.float32), "2", 5, 10, None, 30.0, 3.0, 40.0, (290, -10, 20, 20), lambdas, scale)
        return r[(variant, "none")]["top"], r

    def test_centres_distances_and_gap(self):
        _, r = self.top("mean")
        self.assertEqual(list(np.round(r["d_px"], 6)), [300.0, 50.0])
        self.assertEqual(list(r["gap"]), [1, 1])
        self.assertEqual(rv.box_centre((290, -10, 20, 20)), (300.0, 0.0))

    def test_rankings(self):
        self.assertEqual(self.top("dist")[0], 1)                                                      # h2: 50 px < 300 px
        self.assertEqual([self.top(f"fused{l:g}")[0] for l in (0, 0.1, 1, 8)], [0, 0, 1, 1])
        self.assertEqual(self.top("fused0.1", scale=50.0)[0], 1)
        _, r = self.top("fused1")
        self.assertEqual([round(float(x), 3) for x in r["scores"]["fused1"]], [-2.0, 0.1])
        self.assertEqual(list(r["scores"]["dist"]), [-300.0, -50.0])
        self.assertEqual(r[("fused1", "none")]["rank"], 1)
        self.assertEqual(r[("mean", "none")]["rank"], 2)                                               # the cosine variant puts the correct h2 second

    def test_without_box_there_are_no_distance_variants(self):
        r = rv.evaluate(self.gal, np.array([1, 0, 0], np.float32), "2", 5, 10, None, 30.0, 3.0, 40.0)
        self.assertEqual(r["variants"], list(rv.VARIANTS))
        self.assertIsNone(r["d_px"])

    def test_the_three_no_candidate_reasons(self):
        t = [SimpleNamespace(hypo=1, identity="1", purity=.7, mixed=False, tied=("1",), ids=frozenset("12"), last=cr(9, hypo=1), parts=[[cr(9, hypo=1)]])]
        gal = rv.Gallery(t, {"u1_9": np.array([1, 0, 0], np.float32)})
        why = lambda gt: rv.evaluate(gal, np.array([1, 0, 0], np.float32), gt, 1, 10, None, 30.0, 3.0, 40.0)["reason"]
        self.assertEqual((why(None), why("9"), why("2"), why("1")), ("gt missing", "identity not in history", "identity only a minority in a track", None))


class ChooseLambdaTest(unittest.TestCase):
    """agg vectors [queries, scored, top1, top3, rank sum, n ranked, c0..c5 = (own correct: top1 right, wrong), (own wrong: right, wrong), (own absent: right, wrong)]."""

    def agg(self, **by_set):
        agg = {}
        for sname, cells in by_set.items():                       # cells: {lambda: (corrected, harmed)}
            for lam, (corrected, harmed) in cells.items():
                v = np.zeros(rv.NK, np.int64)
                v[0] = v[1] = corrected + harmed + 1
                v[6], v[7], v[8], v[9] = 1, harmed, corrected, 0
                agg[(sname, "v", "swap", 0, rv.fused_name(lam), "none", "all")] = v
        return agg

    def test_best_net_on_validation_ties_to_the_smaller_lambda(self):
        agg = self.agg(validation={0.0: (2, 0), 1.0: (3, 1), 2.0: (3, 1), 4.0: (2, 0)}, test={0.0: (9, 0), 1.0: (1, 5), 2.0: (1, 5), 4.0: (1, 5)})
        c = rv.choose_lambda(agg, (0.0, 1.0, 2.0, 4.0))
        self.assertEqual((c["lambda"], c["basis"], c["in_sample"]), (0.0, "validation", False))        # nets 2, 2, 2, 2: tie -> 0
        agg = self.agg(validation={0.0: (2, 0), 1.0: (4, 1), 2.0: (4, 1)}, test={0.0: (9, 0), 1.0: (1, 5), 2.0: (1, 5)})
        self.assertEqual(rv.choose_lambda(agg, (0.0, 1.0, 2.0))["lambda"], 1.0)                         # nets 2, 3, 3 -> the smaller of the best two

    def test_in_sample_fallback_without_validation_queries(self):
        agg = self.agg(test={0.0: (1, 0), 1.0: (3, 1), 2.0: (2, 0)})
        c = rv.choose_lambda(agg, (0.0, 1.0, 2.0))
        self.assertEqual((c["lambda"], c["basis"], c["in_sample"]), (1.0, "all (in-sample)", True))      # nets 1, 2, 2 -> the tie goes to 1.0

    def test_validation_present_but_nothing_scored_is_also_in_sample(self):
        agg = self.agg(test={0.0: (1, 0), 1.0: (3, 1)})
        agg[("validation", "v", "swap", 0, "fused0", "none", "all")] = np.zeros(rv.NK, np.int64)
        self.assertTrue(rv.choose_lambda(agg, (0.0, 1.0))["in_sample"])


class SweepFalseLinkTest(unittest.TestCase):
    def test_false_link_counts_new_vehicle_queries_above_the_threshold(self):
        items = [(1.0, 0.0, 0, 1, 1), (.6, 0.0, 0, 0, 1)]                                              # one corrected (score 1.0), one wrong override (.6)
        got = {r["threshold"]: (r["corrected"], r["harmed"], r["false_link"], r["net"], r["net_with_false_links"])
               for r in rv.sweep(items, (None, 0.0, .5, .9, 1.01), new_scores=[.9, .5, .2])}
        self.assertEqual(got, {None: (1, 0, 3, 1, -2), 0.0: (1, 0, 3, 1, -2), .5: (1, 0, 2, 1, -1), .9: (1, 0, 1, 1, 0), 1.01: (0, 0, 0, 0, 0)})
        self.assertEqual(rv.sweep(items, (None,), new_scores=[.9, .5])[0]["n_new_vehicle"], 2)


class NewVehicleRunTest(unittest.TestCase):
    """v4 (test): history h1 (GT 1) frames 8, 9 (E0); a switch at T = 10 with hypotheses 1 and 7. h7 has no history (own absent) and GT 5, a vehicle that is not in the
    history: not scored, `identity not in history`, a new vehicle; its top-1 score = cosine to h1 = E1 . E0 = 0 (post crop E1). h1 post crop (GT 1, E0): own correct, both right."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="probex_rv_nv_"))
        spec = {"a8": (1, 8, "1", E0, (0, 0)), "a9": (1, 9, "1", E0, (0, 0)), "n10": (7, 10, "5", E1, None), "p10": (1, 10, "1", E0, (0, 0))}
        emb = write_video(cls.tmp / "ts", "v4", spec_tracks(spec), [{"problem_id": "s", "type": "switch", "frame": 10, "hypo_ids": [1, 7], "gt_ids": [1], "note": None}])
        write_templates(cls.tmp / "ts", cls.tmp / "t", "v4", emb, split="test")
        with contextlib.redirect_stderr(io.StringIO()):
            cls.res = rv.run(cls.tmp / "ts", cls.tmp / "t", cls.tmp / "o", sheets=False, make_plots=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_new_vehicle_is_counted_as_a_false_link_risk(self):
        u = self.res["unscored"]["both"]
        self.assertEqual((u["total"], u["no_gt"], u["new_vehicle"], u["no_correct_other"]), (1, 0, 1, 0))
        t = {r["threshold"]: r for r in self.res["threshold"]["both"]}
        self.assertEqual((t[None]["n_new_vehicle"], t[None]["false_link"], t[0.0]["false_link"], t[0.05]["false_link"]), (1, 1, 1, 0))   # its score 0 passes t = 0 only
        self.assertEqual((t[None]["net"], t[None]["net_with_false_links"]), (0, -1))
        row = [r for r in csv_rows(self.tmp / "o" / "per_query.csv") if r["hypo"] == "7"][0]
        self.assertEqual((row["scored"], row["own_status"], row["no_candidate_reason"]), ("0", "own_absent", "identity not in history"))
        r = (self.tmp / "o" / "report.md").read_text(encoding="utf-8")
        self.assertIn("own_absent = new vehicle, the false-link risk, **1**", r)
        self.assertIn("| 0.00 | 0 | 0 | 0 | 1 | +0 | -1 |", r)


class IndexTest(unittest.TestCase):
    def test_frame_index_equals_a_scan_of_every_crop(self):
        rng = np.random.RandomState(3)
        crops = [cr(int(f), str(rng.randint(1, 4)), int(h), uid=f"c{i}") for i, (f, h) in enumerate(zip(rng.randint(0, 80, 300), rng.randint(1, 9, 300)))]
        by = frames_of(crops)
        for T in (10, 40, 79):
            tracks = rv.build_tracks(by, T, 20, 3, 2)
            want = sorted({c.hypo for c in crops if T - 20 <= c.frame < T})
            self.assertEqual([t.hypo for t in tracks], want)
            for t in tracks:
                self.assertEqual([c.crop_uid for c in t.crops], [c.crop_uid for c in sorted((c for c in crops if c.hypo == t.hypo and T - 20 <= c.frame < T),
                                                                                           key=lambda c: (c.frame, c.crop_uid))])


class CorrectabilityTest(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        with contextlib.redirect_stderr(io.StringIO()):
            cls.res = rv.run(cls.data, cls.tdir, cls.tmp / "o", sheets=False, lambdas=LAMS)
        cls.c = cls.tmp / "o" / "correctability"
        cls.df = cb.read_csv(cls.tmp / "o" / "per_query.csv")

    def outcome(self, v):
        oc = cb.classify(self.df, v)
        return {(r.video, int(r.frame), int(r.hypo)): oc[i] for i, r in self.df.iterrows()}

    def test_query_classes_headline_and_fused(self):
        o = self.outcome("mean")
        self.assertEqual([o[("v1", 10, 1)], o[("v1", 11, 1)], o[("v1", 10, 2)], o[("v1", 11, 2)], o[("v1", 12, 2)], o[("v1", 12, 1)]],
                         ["corrected", "not corrected: wrong rank", "corrected", "not corrected: wrong rank", "no candidate", "no candidate"])
        self.assertEqual([o[("v2", 10, 4)], o[("v2", 11, 4)], o[("v2", 10, 3)], o[("v2", 11, 3)]], ["corrected", "corrected", "corrected", "both right"])
        f = self.outcome("fused1")
        self.assertEqual([f[("v1", 11, 1)], f[("v1", 11, 2)], f[("v2", 11, 3)], f[("v2", 10, 3)]], ["corrected", "corrected", "harmed", "corrected"])
        self.assertEqual(self.df.set_index(["video", "frame", "hypo"]).loc[("v1", 12, 2), "no_candidate_reason"], "gt missing")
        self.assertEqual(self.df.set_index(["video", "frame", "hypo"]).loc[("v1", 12, 1), "no_candidate_reason"], "identity not in history")

    def test_without_pandas_the_module_imports_and_the_run_skips_correctability(self):
        with mock.patch.object(cb, "pd", None):
            with self.assertRaisesRegex(RuntimeError, "needs pandas"):
                cb.build(self.tmp / "o", self.data, "mean", None)
            res = self.go("nopd")
        self.assertIn("needs pandas", self.last_err)
        self.assertFalse((self.tmp / "nopd" / "correctability").exists())
        self.assertIsNone(res["correctability"])
        self.assertIn("Correctability not written: correctability needs pandas", (self.tmp / "nopd" / "report.md").read_text(encoding="utf-8"))
        self.assertFalse(yaml.safe_load((self.tmp / "nopd" / "config.yaml").read_text(encoding="utf-8"))["correctability"])   # what was done: a rerun with pandas is not "the same options"
        self.assertTrue((self.tmp / "nopd" / "per_query.csv").exists())

    def test_fused_variant_missing_in_the_folder_is_a_clear_error(self):
        with contextlib.redirect_stderr(io.StringIO()):
            rv.run(self.data, self.tdir, self.tmp / "nodist", sheets=False, make_plots=False, distance_factor=False)
        with self.assertRaisesRegex(SystemExit, "no column top1_correct_dist, top1_correct_fused1"):
            cb.main(["--recovery-out", str(self.tmp / "nodist"), "--dataset", str(self.data), "--fused-variant", "fused1", "--no-plots"])
        with self.assertRaisesRegex(SystemExit, "no column top1_correct_nope"):
            cb.main(["--recovery-out", str(self.tmp / "nodist"), "--dataset", str(self.data), "--head", "nope", "--no-plots"])

    def test_fused_section_of_the_report_says_in_sample(self):
        self.assertIn("its rows over all videos are in-sample for lambda*", (self.tmp / "o" / "report.md").read_text(encoding="utf-8"))

    def test_counts_rates_and_summary(self):
        t = pd.read_csv(self.c / "correctability.csv")
        a = t[(t.variant == "reid") & (t.grouping == "all")].iloc[0]
        self.assertEqual([int(a[k]) for k in ("n_queries", "both right", "corrected", "not corrected: wrong rank", "harmed", "no candidate", "gt missing",
                                               "identity not in history", "tracker_errors")], [10, 1, 5, 2, 0, 2, 1, 1, 7])
        self.assertAlmostEqual(a["corrected_rate"], 5 / 7)
        f = t[(t.variant == "fused") & (t.grouping == "all")].iloc[0]
        self.assertEqual([int(f[k]) for k in ("both right", "corrected", "not corrected: wrong rank", "harmed", "no candidate")], [0, 7, 0, 1, 2])
        ty = t[(t.variant == "reid") & (t.grouping == "type")].set_index("group")
        self.assertEqual((int(ty.loc["swap", "corrected"]), int(ty.loc["switch", "corrected"]), int(ty.loc["swap", "no candidate"])), (2, 3, 2))
        self.assertEqual(set(t[(t.variant == "reid") & (t.grouping == "video")].group), {"v1", "v2"})
        self.assertEqual(self.res["correctability"]["reid"]["corrected"], 5)
        self.assertEqual(self.res["correctability"]["fused"]["harmed"], 1)

    def test_problem_outcomes_and_upper_bound(self):
        po = pd.read_csv(self.c / "problem_outcomes.csv")
        got = {(r.variant, r.problem_id): (r.outcome, r.errors, r.fixed) for r in po.itertuples()}
        self.assertEqual(got, {("reid", "p1"): ("partly correctable", 2, 1), ("reid", "p2"): ("fully correctable", 1, 1),
                               ("fused", "p1"): ("fully correctable", 2, 2), ("fused", "p2"): ("fully correctable", 1, 1)})
        pp = cb.read_csv(self.tmp / "o" / "per_problem.csv")
        d = cb.problem_outcomes(pp.assign(scored=0), "mean")                                         # no scored track query at all: no candidate
        self.assertEqual(set(d.outcome), {"no candidate"})
        e = cb.problem_outcomes(pp.assign(own_status="own_correct", top1_correct_mean=1), "mean")    # nobody is wrong and re-ID agrees: no tracker error
        self.assertEqual(set(e.outcome), {"no tracker error"})
        h = cb.problem_outcomes(pp.assign(own_status="own_correct", top1_correct_mean=0), "mean")    # the tracker is right and re-ID breaks it: harmed
        self.assertEqual((set(h.outcome), set(h.harmed)), ({"harmed"}, {2}))                      # two scored track queries per problem, both broken
        n = cb.problem_outcomes(pp.assign(top1_correct_mean=0), "mean")                              # errors, none put right
        self.assertEqual(set(n.outcome), {"not correctable"})
        r = (self.tmp / "o" / "report.md").read_text(encoding="utf-8")
        self.assertIn("| both | 2 | 0 | 0 | 1 | 1 | 0 | 0 | 100.0% |", r)       # no tracker error, harmed, fully, partly, not, no candidate

    def test_factor_bins_masking_and_rates(self):
        t = pd.read_csv(self.c / "correctability.csv")
        fac = t[(t.variant == "reid") & t.grouping.str.startswith("factor")]
        self.assertTrue(len(fac) > 5)
        self.assertTrue((fac.masked == 1).all())                                                      # 7 tracker errors in the whole data set: every bin has fewer than 10
        self.assertTrue(fac.corrected_rate.isna().all())
        big = pd.concat([self.df] * 3, ignore_index=True)                                            # 21 errors: the bins with all of them are not masked
        rows = cb.tidy_rows(big, "reid", cb.classify(big, "mean"))
        gap = [r for r in rows if r["grouping"] == "factor: gap to the correct track (frames)"]
        self.assertEqual([(r["group"], r["tracker_errors"], r["masked"]) for r in gap], [("<3", 21, 0)])
        self.assertAlmostEqual(gap[0]["corrected_rate"], 5 / 7)
        kp = [r for r in rows if r["grouping"] == "factor: visible keypoints"]
        self.assertEqual([(r["group"], r["masked"]) for r in kp], [("unknown", 0)])
        self.assertEqual(list(cb.bin_series(pd.Series([5, 25, 99, 100, 1000, np.nan]), [25, 100])), ["<25", "25 to 100", "25 to 100", ">=100", ">=100", "unknown"])

    def test_plots_and_montages_are_readable(self):
        for tag in ("reid", "fused"):
            for name in ("outcomes_by_type_video", "problem_outcomes", "rate_by_factor", "margin_vs_distance", "rank_of_correct", "status_vs_outcome"):
                img = cv2.imread(str(self.c / "plots" / f"{name}_{tag}.png"))
                self.assertIsNotNone(img, (name, tag))
                self.assertGreater(img.shape[1], 300)
        self.assertIsNotNone(cv2.imread(str(self.c / "plots" / "outcomes_by_variant.png")))
        for d in (self.c / "examples", self.c / "examples" / "fused"):
            for name in ("corrected", "uncorrected_wrong_rank", "no_candidate", "harmed"):
                img = cv2.imread(str(d / f"{name}.jpg"))
                self.assertIsNotNone(img, (d, name))
                self.assertEqual(img.shape[1], cb.COLS * cb.CASE_W)
        self.assertEqual(cv2.imread(str(self.c / "examples" / "corrected.jpg")).shape[0], 26 + 2 * cb.CASE_H)    # 5 cases in 3 columns: 2 rows
        r = (self.tmp / "o" / "report.md").read_text(encoding="utf-8")
        self.assertIn("## What can be corrected", r)
        self.assertIn("(correctability/examples/corrected.jpg)", r)

    def test_cases_are_deterministic_and_spread_over_videos(self):
        df = pd.DataFrame({"video": ["a"] * 30 + ["b"] * 3, "problem_id": ["p"] * 33, "frame": list(range(30)) + [1, 2, 3], "hypo": [1] * 33})
        pick = cb.pick_cases(df, 24)
        self.assertEqual(len(pick), 24)
        self.assertEqual(set(pick["video"]), {"a", "b"})
        self.assertEqual(list(pick["frame"]), list(cb.pick_cases(df, 24)["frame"]))
        self.assertEqual(sorted(pick[pick.video == "b"]["frame"]), [1, 2, 3])
        self.assertEqual(len(cb.pick_cases(df[df.video == "b"], 24)), 3)

    def test_case_tiles_text(self):
        gal = {("v1", "p1", 1): {"last_crop_uid": "v1/crops/a9.jpg", "identity": "1"}, ("v1", "p1", 2): {"last_crop_uid": "v1/crops/b9.jpg", "identity": "2"},
               ("v1", "p1", 9): {"last_crop_uid": "v1/crops/z9.jpg", "identity": "3"}}
        r = self.df[(self.df.frame == 11) & (self.df.hypo == 1) & (self.df.video == "v1")].iloc[0]
        q, own, cor, top = cb.case_tiles(r, gal, "mean")
        self.assertEqual((q["l1"], own["l1"], cor["l1"], top["l1"]), ("h=1 GT=2", "h=1 GT=1", "h=2 GT=2", "h=9 GT=3"))
        self.assertEqual((own["uid"], cor["uid"], top["uid"]), ("v1/crops/a9.jpg", "v1/crops/b9.jpg", "v1/crops/z9.jpg"))
        self.assertIn("rank 2", cor["l2"])
        self.assertEqual(top["l3"], "d=220px")

    def test_standalone_cli_and_skip_flag(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cb.main(["--recovery-out", str(self.tmp / "o"), "--dataset", str(self.data), "--fused-variant", "fused1", "--no-plots"]), 0)
        self.assertIn("### Problem outcomes: fused (lambda*)", out.getvalue())
        res = self.go("noc", make_correctability=False)
        self.assertNotIn("correctability", [p.name for p in (self.tmp / "noc").iterdir()])
        self.assertIsNone(res["correctability"])
        self.assertNotIn("## What can be corrected", (self.tmp / "noc" / "report.md").read_text(encoding="utf-8"))


class WideLayoutTest(unittest.TestCase):
    """Pure layout of a gallery of n tracks (random embeddings): columns, marks over the whole gallery, status text, parts, geometry."""

    def wide(self, n, seed=0, n_rows=3, kp=False, history=False):
        rng = np.random.RandomState(seed)
        by, U = {}, {}
        vis = lambda: int(rng.randint(1, 2 ** 14)) if kp else None
        for h in range(1, n + 1):
            for f in range(5, 9):
                ident = None if (h == 4 and f == 5) else str(1 + h % 3)
                c = cr(f, ident, h, (h, 0), uid=f"h{h}f{f}", bbox=(40 * h, 0, 20, 20), vis=vis())
                by.setdefault(h, []).append(c)
                U[c.crop_uid] = rv.unit(rng.randn(8))
        by = frames_of(*by.values())
        post = []
        for h in (1, 2):
            for f in range(10, 10 + n_rows):
                c = cr(f, str(1 + (h + 1) % 3), h, (h, 0), uid=f"p{h}f{f}", bbox=(40 * h + 5, 0, 20, 20), vis=vis())
                post.append(c)
                U[c.crop_uid] = rv.unit(rng.randn(8))
        tracks = rv.build_tracks(by, 10, 60, 3, 2)
        gal = rv.Gallery(tracks, U)
        blocks = []
        for h in (1, 2):
            rows = []
            for q in [c for c in post if c.hypo == h]:
                res = rv.evaluate(gal, U[q.crop_uid], q.identity, q.hypo, q.frame, q.position, 30.0, 3.0, 40.0, q.bbox, (1.0,), 100.0, [q] if kp else None)
                r, f = res[("mean", "none")], res[("fused1", "none")]
                rows.append({"crop": q, "offset": q.frame - 10, "gt": q.identity, "status": res["status"], "scored": res["scored"],
                             "why": "no GT", "top1": r["top"], "top1_correct": r["top1_correct"], "rank": r["rank"], "verdict": rv.verdict(res),
                             "scores": res["scores"], "correct": res["correct"], "own": res["own"], "d_px": res["d_px"], "gap": res["gap"], "fused_top1": f["top"],
                             "fused_correct": f["top1_correct"], "fused_verdict": rv.verdict(res, "fused1"), "kp": res.get("kp"),
                             **({"n_vis_text": "n_vis s:12,13 m:14,11 e:9,10", "head": [f"h={h} GT={q.identity} (100%)", "history f5-f8", "sampled s:5;6|m:7|e:8"]}
                                if history else {"n_vis_text": f"n_vis {q.n_visible}"} if kp else {})})
            blocks.append({"hypo": h, "title": f"h={h}", "rows": rows})
        prob = {"problem_id": "w", "type": "swap", "frame": 10, "hypo_ids": [1, 2], "gt_ids": [1, 2]}
        params = {"queries": "involved", "offset": 0, "post": 10, "window": 60, "parts": 3, "per_part": 2,
                  "direction": "history_query" if history else "post_query"}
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
                self.assertIn(f"fused: {'correct' if r['fused_correct'] else 'wrong'} -> {r['fused_verdict']}", lines)
                self.assertEqual(len(lines), 7)
                self.assertEqual(sum(c["fused_top1"] for c in cells), 1)
                self.assertEqual([c["d_px"] for c in cells], [abs(40 * (r["crop"].hypo - (j + 1)) + 5.0) for j in range(len(cells))])   # centre 40 h + 15 against 40 (j + 1) + 10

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

    def test_distance_texts_fused_mark_and_mixed_tag_in_the_geometry(self):
        for n in (5, 17):
            lay, _, _ = self.wide(n)
            lay["gallery"][2]["mixed"] = True
            for k, part in enumerate(lay["parts"]):
                g = rs.sheet_geometry(lay, k)
                texts = [t["text"] for t in g["texts"]]
                n_rows = sum(len(b["rows"]) for b in lay["blocks"])
                self.assertEqual(sum(t.startswith("d=") and t.endswith("px") for t in texts), n_rows * len(part["cols"]))
                self.assertEqual(texts.count("f"), sum(any(r["cells"][j]["fused_top1"] for j in part["cols"]) for b in lay["blocks"] for r in b["rows"]))
                self.assertEqual(texts.count("mixed"), int(2 in part["cols"]))
            first = [t["text"] for t in rs.sheet_geometry(lay, 0)["texts"] if t["text"].startswith("d=")][0]
            self.assertEqual(first, "d=%d" % round(lay["blocks"][0]["rows"][0]["cells"][lay["parts"][0]["cols"][0]]["d_px"]) + "px")
        self.assertTrue(any("`f`" in t and "fused" in t for t in rs.LEGEND))

    def test_column_info_thumbnail_frames_and_gap_texts_are_complete_and_inside(self):
        """Window history of a wide-test track: 4 crops (frames 5..8) in groups 2 / 1 / 1, all 4 sampled (4 < 3 x 2), first sampled crops at frames 5, 7, 8."""
        for n in (5, 16, 17):
            lay, tracks, _ = self.wide(n)
            self.assertEqual(lay["gallery"][0]["info"], ["n=4 sampled 4", "s2 m1 e1", "f5-f8"])
            for k, part in enumerate(lay["parts"]):
                g = rs.sheet_geometry(lay, k)
                texts = [t["text"] for t in g["texts"]]
                for t in texts:
                    self.assertNotEqual(t, "", t)
                cols = part["cols"]
                for line in ("n=4 sampled 4", "s2 m1 e1", "f5-f8"):
                    self.assertEqual(texts.count(line), len(cols), line)                              # none is cut at 80 px tiles
                for line in ("s f5", "m f7", "e f8"):
                    self.assertEqual(texts.count(line), len(cols), line)
                self.assertEqual(sum(t.startswith("gap ") for t in texts), len(g["cells"]))
                self.assertIn("gap 2f", texts)                                                       # the rows are at frames 10, 11, 12; the last history frame is 8
                self.assertIn("gap 4f", texts)
                tile = g["tile"]
                for ce in g["cells"]:
                    for t in g["texts"]:
                        if (t["text"].startswith(("d=", "gap ")) or t["text"] == "f") and ce["x"] <= t["x"] < ce["x"] + tile and ce["y"] <= t["y"] < ce["y"] + tile:
                            bx = t["box"]
                            self.assertTrue(ce["x"] <= bx[0] and bx[2] <= ce["x"] + tile and ce["y"] <= bx[1] and bx[3] <= ce["y"] + tile, (n, t["text"], bx))
                self.assertGreater(min(t["box"][1] for t in g["texts"] if t["text"] == "n=4 sampled 4"), g["col_tiles"][0]["y"] + g["strip_h"])   # under the strip
                first_row_y = min(r["y"] for r in g["rows"])
                self.assertGreater(first_row_y, max(t["box"][3] for t in g["texts"] if t["text"] in ("INV", "mixed") or t["text"].startswith("f5-")))

    def test_header_height_grows_with_the_column_header(self):
        lay, _, _ = self.wide(5)
        g = rs.sheet_geometry(lay, 0)
        self.assertGreaterEqual(g["rows"][0]["y"], g["col_tiles"][0]["y"] + g["strip_h"] + 12 + rs.INFO_LINE * 5)

    def test_rows_without_the_distance_factor_have_no_d_text_and_no_fused_line(self):
        lay, _, _ = self.wide(4)
        for b in lay["blocks"]:
            for r in b["rows"]:
                for key in ("d_px", "gap", "fused_top1", "fused_correct", "fused_verdict"):
                    r.pop(key, None)
        lay = rs.sheet_layout({"problem_id": "w", "type": "swap", "frame": 10, "hypo_ids": [1, 2], "gt_ids": [1, 2]}, [g["track"] for g in lay["gallery"]],
                              [{"hypo": b["hypo"], "title": b["title"], "rows": b["rows"]} for b in lay["blocks"]], "v1", "m",
                              {"queries": "involved", "offset": 0, "post": 10, "window": 60, "parts": 3, "per_part": 2})
        texts = [t["text"] for t in rs.sheet_geometry(lay, 0)["texts"]]
        self.assertFalse(any(t.startswith(("d=", "gap ")) or t == "f" for t in texts))
        self.assertEqual(len(rs.row_lines(lay, lay["blocks"][0]["rows"][0], 0)), 6)

    def assert_no_overlaps(self, lay, n):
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

    def test_no_text_overlaps_and_everything_is_inside_at_any_gallery_size(self):
        for n in (5, 16, 17, 35):
            self.assert_no_overlaps(self.wide(n)[0], n)

    def test_keypoint_cells_and_history_rows_have_no_overlaps_and_show_kp_and_nvis(self):
        for n, history in ((5, False), (16, False), (17, True), (35, True)):
            lay, tracks, _ = self.wide(n, kp=True, history=history)
            self.assertTrue(lay["kp"])
            self.assertGreaterEqual(lay["tile"], rs.KP_TILE)
            self.assert_no_overlaps(lay, (n, history))
            for k, part in enumerate(lay["parts"]):
                g = rs.sheet_geometry(lay, k)
                texts = [t["text"] for t in g["texts"]]
                self.assertEqual(sum(t.startswith("kp ") for t in texts), len(g["cells"]))               # one kp line per cell
                self.assertEqual(sum(t.startswith("nvis ") for t in texts), sum(len(g_["track"].parts) for g_ in (lay["gallery"][j] for j in part["cols"])))
                self.assertTrue(all(re.fullmatch(r"kp \d+/\d+ \(\d+%\)|kp n/a", t) for t in texts if t.startswith("kp ")))
            row = lay["blocks"][0]["rows"][0]
            lines = rs.row_lines(lay, row, 0)
            self.assertEqual(lines[0], f"h=1 GT={row['gt']} (100%)" if history else f"h=1 GT={row['gt']}")
            self.assertEqual(lines[1], "history f5-f8" if history else f"frame {row['crop'].frame} (offset +0)")
            self.assertEqual(lines[-1], "n_vis s:12,13 m:14,11 e:9,10" if history else f"n_vis {row['crop'].n_visible}")
            self.assertTrue(any("sampled" in x for x in lines) == history)
            self.assertIn("history track" if history else "post-event crops", " ".join(rs.legend_of(lay)))
            self.assertIn("Keypoints", rs.legend_of(lay)[-1])
        lay, _, _ = self.wide(5)
        self.assertFalse(lay["kp"])
        self.assertFalse(any(t["text"].startswith(("kp ", "nvis ")) for t in rs.sheet_geometry(lay, 0)["texts"]))      # without keypoints nothing changes

    def test_kp_text(self):
        self.assertEqual(rs.kp_text((9.0, 14.0, 9 / 14)), "kp 9/14 (64%)")
        self.assertEqual(rs.kp_text((0.0, 0.0, 0.0)), "kp 0/0 (0%)")
        self.assertEqual(rs.kp_text(None), "kp n/a")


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

    def report(self, name):
        return (self.tmp / name / "report.md").read_text(encoding="utf-8")

    def test_no_sheets_line_in_report_and_stdout(self):
        res = self.go("ns1", sheets=False)
        self.assertEqual(rv.no_sheets_line(res["sheets"]), "no sheets written, reason: `--no-sheets`")
        self.assertIn("no sheets written, reason: `--no-sheets`", self.report("ns1"))
        argv = ["--dataset", str(self.data), "--templates", str(self.tdir), "--out", str(self.tmp / "ns2"), "--no-plots", "--no-sheets"]
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            rv.main(argv)
        self.assertIn("no sheets written, reason: `--no-sheets`", out.getvalue())
        self.go("ns3", sheets=True)                                                                     # written without --videos-dir: no line
        self.assertNotIn("no sheets written", self.report("ns3"))
        self.assertIn("context panel: not requested", (self.tmp / "ns3" / "sheets" / "v1" / "index.md").read_text(encoding="utf-8"))

    def test_all_problems_skipped_is_not_reported_as_no_problem(self):
        res = self.go("ns5", sheets=True, post_offset=100)                                              # no crop 100 frames after T: every problem is skipped
        self.assertEqual(res["sheets"]["n"], 0)
        want = "no sheets written, reason: 4 problems with an event frame, all skipped: no gallery track"
        self.assertIn(want, self.report("ns5"))
        self.assertNotIn("no swap / switch problem", self.report("ns5"))

    def test_sheet_write_error_is_reported_and_the_run_goes_on(self):
        with mock.patch.object(rv.recovery_sheets, "write_video_sheets", side_effect=RuntimeError("cannot write")):
            res = self.go("ns4", sheets=True)
        self.assertIn("no sheets written, reason: write errors (v1: cannot write; v2: cannot write)", self.report("ns4"))
        self.assertIn("- v1: sheets not written (cannot write)", self.report("ns4"))
        self.assertEqual(res["sheets"]["n"], 0)
        self.assertTrue((self.tmp / "ns4" / "per_query.csv").exists())

    def test_max_sheets_and_no_sheets_and_row_cap(self):
        res = self.go("sh2", sheets=True, max_sheets=1)
        self.assertEqual((res["sheets"]["n"], res["sheets"]["dropped"]), (1, 1))
        self.assertEqual(len(list((self.tmp / "sh2" / "sheets").glob("*/*.jpg"))), 1)
        self.assertIn("1 dropped", (self.tmp / "sh2" / "report.md").read_text(encoding="utf-8") + "1 dropped")
        res = self.go("sh3", sheets=False)
        self.assertFalse((self.tmp / "sh3" / "sheets").exists())
        self.assertFalse(res["sheets"]["enabled"])


# ---------------------------------------------------------------- history_query (docs/FULL_EVAL.md 4d) and keypoints

def kcrop(vis, frame=1, hypo=1):
    """A crop with the visible keypoint indices `vis` (None = no keypoint information)."""
    return Crop(f"k{hypo}_{frame}", Path("k"), frame, hypo, None, (0, 0, 1, 1), None, None, None if vis is None else len(vis), None,
                None if vis is None else sum(1 << i for i in vis))


class KeypointOverlapTest(unittest.TestCase):
    def test_shared_over_union_of_one_pair(self):
        self.assertEqual(rv.kp_overlap([kcrop([0, 1, 2, 3])], [kcrop([2, 3, 4])]), (2.0, 5.0, 0.4))                # shared {2, 3}, union {0..4}
        self.assertEqual(rv.kp_overlap([kcrop([5])], [kcrop([5])]), (1.0, 1.0, 1.0))
        self.assertEqual(rv.kp_overlap([kcrop([0, 1])], [kcrop([2, 3])]), (0.0, 4.0, 0.0))

    def test_empty_union_is_rate_zero_not_unknown(self):
        self.assertEqual(rv.kp_overlap([kcrop([])], [kcrop([])]), (0.0, 0.0, 0.0))
        self.assertEqual(rv.kp_overlap([kcrop([])], [kcrop([1])]), (0.0, 1.0, 0.0))

    def test_crops_without_keypoints_are_excluded_never_a_crash(self):
        self.assertIsNone(rv.kp_overlap([kcrop(None)], [kcrop([1])]))
        self.assertIsNone(rv.kp_overlap([], [kcrop([1])]))
        # only the pair (a, b) counts: the crop without keypoints drops out of the pooling
        self.assertEqual(rv.kp_overlap([kcrop([0, 1, 2, 3]), kcrop(None)], [kcrop([2, 3, 4])]), (2.0, 5.0, 0.4))

    def test_several_crops_pool_shared_and_union(self):
        # pairs: (a, b1) shared 2 union 5; (a, b2) {0, 1} shared 2 union 4 -> mean 2 / 4.5, rate 4 / 9
        s, u, r = rv.kp_overlap([kcrop([0, 1, 2, 3])], [kcrop([2, 3, 4]), kcrop([0, 1])])
        self.assertEqual((s, u), (2.0, 4.5))
        self.assertAlmostEqual(r, 4 / 9)
        self.assertEqual(rv.mean_visible([kcrop([1, 2]), kcrop(None), kcrop([1, 2, 3, 4])]), 3.0)
        self.assertIsNone(rv.mean_visible([kcrop(None)]))

    def test_load_video_builds_the_mask_from_visible_indices_or_the_flags(self):
        tmp = Path(tempfile.mkdtemp(prefix="probex_kp_"))
        try:
            tracks = boxed({"a": (1, 1, "1", E0, None), "b": (1, 2, "1", E0, None), "c": (1, 3, "1", E0, None), "d": (1, 4, "1", E0, None)})
            kp = {"a": {"n_visible": 3, "visible_indices": [0, 2, 5]}, "b": {"n_visible": 2, "visible": [1, 0, 1]}, "c": {"n_visible": 4}, "d": None}
            for _, items in tracks.values():
                for c, _e in items:
                    k = kp[Path(c["crop_file"]).stem]
                    if k:
                        c["keypoints"] = k
            emb = write_video(tmp / "ts", "v", tracks, [], with_images=False)
            write_templates(tmp / "ts", tmp / "t", "v", emb)
            ctx = rv.load_ctx(tmp / "ts", "v", tmp / "t" / "validation" / "v.npz", "validation/v")
            got = {Path(u).stem: (c.vis, c.n_visible) for u, c in ctx["crops"].items()}
            self.assertEqual(got, {"a": (0b100101, 3), "b": (0b101, 2), "c": (None, 4), "d": (None, None)})       # n_visible only: no mask, no kp_rate
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class InverseTest(Base):
    """history_query on the fixture of the module docstring (derivations in the comments of each test; E0 E1 E2 Z as above).
    v1 swap p1 at T = 10, queries = the history tracks of h1 (GT 1: E0 E0 E1, one crop per part) and h2 (GT 2: E2 E2 E2);
    candidates = the post-event tracks (frames 10..19): h1 {q1 E2, q2 Z, q8 E1} GT votes 2 2 9 -> "2" purity 2/3, h2 {q3 E0, q4 E1, q7 E0} -> "1" (the crop without
    GT is not counted), h9 {q5 Z, q6 E2} -> "3".
    Query h1 (mean E0 E0 E1 = (2/3, 1/3, 0)): mean score h1 .178, h2 5/9 = .556, h9 .1 -> top-1 h2 = the correct one (GT "1"), own h1 (GT "2") wrong: CORRECTED, rank 1.
    Query h2 (E2): h1 .6, h2 0, h9 .9 -> top-1 h9 wrong; the correct candidate is h1 (GT "2"), rank 2; own h2 (GT "1") wrong.
    start / mid / end of query h1 = E0 / E0 / E1; start h2 > h1 (correct), end h1 .533 > h2 .333 (wrong); max: h1 1.0 = h2 1.0 tie -> h1 (wrong);
    query h2 max: h1 1.0 = h9 1.0 tie -> h1 (correct).
    v2 switch p2: query h3 (history c8 E0, c9 E1, GT 7), candidates h3 {r3 E2 GT 8, r4 E0 GT 7} (a tie: identity "7", purity .5, mixed) and h4 {r1, r2 Q} GT 7:
    scores h3 .25, h4 .7; h4 correct (and h3 too: its identity is "7"); own = h3: own_correct. h4 has no history, so it is not a query."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        with contextlib.redirect_stderr(io.StringIO()):
            cls.inv = rv.run(cls.data, cls.tdir, cls.tmp / "hq", sheets=False, lambdas=LAMS, direction="history_query")
            cls.pq = rv.run(cls.data, cls.tdir, cls.tmp / "pq", sheets=False, lambdas=LAMS)

    def q(self, name="hq"):
        return {(r["video"], r["hypo"]): r for r in csv_rows(self.tmp / name / "per_query.csv")}

    def test_queries_are_the_history_tracks_and_the_gallery_the_post_event_tracks(self):
        q = self.q()
        self.assertEqual(sorted(q), [("v1", "1"), ("v1", "2"), ("v2", "3")])                       # h4 of v2 has no history: not a query; h9 is not involved
        r = q[("v1", "1")]
        self.assertEqual((r["frame"], r["offset"], r["query_crop_uid"], r["query_gt"], r["n_gallery"]), ("9", "0", "v1/crops/a9.jpg", "1", "3"))
        self.assertEqual((r["query_purity"], r["query_mixed"], r["query_first_frame"], r["query_sampled_frames"]), ("1.0", "0", "7", "s:7|m:8|e:9"))
        g = {(x["video"], x["problem_id"], x["hypo"]): x for x in csv_rows(self.tmp / "hq" / "gallery.csv")}
        self.assertEqual(sorted(k for k in g if k[1] == "p1"), [("v1", "p1", "1"), ("v1", "p1", "2"), ("v1", "p1", "9")])
        h1, h2, h9 = (g[("v1", "p1", h)] for h in ("1", "2", "9"))
        self.assertEqual((h1["identity"], h1["purity"], h1["mixed"], h1["n_window_crops"], h1["first_frame"], h1["last_frame"]), ("2", "0.6667", "0", "3", "10", "12"))
        self.assertEqual((h2["identity"], h2["purity"]), ("1", "1.0"))                                # the crop without GT is not in the denominator
        self.assertEqual((h9["identity"], h9["sampled_frames"], h9["crops_per_part"]), ("3", "s:10|me:11", "1;1"))
        self.assertEqual((h1["sampled_frames"], h1["anchor_crop_uid"]), ("s:10|m:11|e:12", "v1/crops/q1.jpg"))      # every crop is a candidate crop; anchor = the FIRST crop
        h3 = g[("v2", "p2", "3")]
        self.assertEqual((h3["identity"], h3["purity"], h3["mixed"], h3["tied_identities"]), ("7", "0.5", "1", "7;8"))
        gp = {(x["problem_id"], x["hypo"]): x for x in csv_rows(self.tmp / "pq" / "gallery.csv")}
        self.assertEqual(gp[("p1", "1")]["anchor_crop_uid"], "v1/crops/a9.jpg")                       # post_query: the LAST history crop

    def test_own_status_in_the_inverse_direction(self):
        q = self.q()
        self.assertEqual([q[k]["own_status"] for k in (("v1", "1"), ("v1", "2"), ("v2", "3"))], ["own_wrong", "own_wrong", "own_correct"])
        self.assertEqual([q[k]["verdict"] for k in (("v1", "1"), ("v1", "2"), ("v2", "3"))], ["CORRECTED", "same", "same"])
        self.assertEqual([q[k]["rank_first_correct"] for k in (("v1", "1"), ("v1", "2"), ("v2", "3"))], ["1", "2", "1"])
        self.assertEqual([q[k]["top1_hypo"] for k in (("v1", "1"), ("v1", "2"), ("v2", "3"))], ["2", "9", "4"])
        self.assertAlmostEqual(float(q[("v1", "1")]["score_top1_mean"]), 5 / 9, places=5)
        self.assertAlmostEqual(float(q[("v1", "2")]["score_top1_mean"]), .9, places=5)
        self.assertEqual((q[("v1", "1")]["clean"], q[("v2", "3")]["clean"]), ("1", "0"))                # the correct candidate h3 of v2 is mixed and tied for "7"

    def test_counts_and_variants(self):
        sw, sc = self.m(self.inv, "swap"), self.m(self.inv, "switch")
        self.assertEqual((sw["n_queries"], sw["n_scored"], sw["own_wrong"], sw["corrected"], sw["harmed"], sw["top1"], sw["mean_rank"]), (2, 2, 2, 1, 0, 0.5, 1.5))
        self.assertEqual((sc["n_queries"], sc["n_scored"], sc["own_correct"], sc["corrected"], sc["harmed"], sc["top1"]), (1, 1, 1, 0, 0, 1.0))
        both = self.m(self.inv)
        self.assertEqual((both["n_scored"], both["own_correct"], both["own_wrong"], both["own_absent"], both["corrected"], both["net"]), (3, 1, 2, 0, 1, 1))
        rows = {r["hypo"]: r for r in csv_rows(self.tmp / "hq" / "per_query.csv") if r["video"] == "v1"}
        for v, want in (("mean", ("1", "0")), ("start", ("1", "0")), ("mid", ("1", "0")), ("end", ("0", "0")), ("max", ("0", "1"))):
            self.assertEqual((rows["1"][f"top1_correct_{v}"], rows["2"][f"top1_correct_{v}"]), want, v)
        self.assertEqual(self.pq["direction"], "post_query")
        self.assertEqual(self.inv["direction"], "history_query")

    def test_pixel_distance_is_last_query_crop_to_first_candidate_crop(self):
        q = self.q()
        r = q[("v1", "1")]                                                                         # last box a9 (100, 100); first post boxes q1 (290, 100) h1, q3 (110, 100) h2, q5 (500, 100) h9
        self.assertEqual([float(r[k]) for k in ("d_px_top1", "gap_top1", "d_px_correct", "gap_correct", "d_px_own", "gap_own")], [10.0, 1.0, 10.0, 1.0, 190.0, 1.0])
        r = q[("v1", "2")]                                                                         # last box b9 (300, 100): h1 10, h2 190, h9 200; top-1 h9, correct h1
        self.assertEqual([float(r[k]) for k in ("d_px_top1", "d_px_correct", "d_px_own")], [200.0, 10.0, 190.0])
        r = q[("v2", "3")]                                                                         # last box c9 (100, 300): candidate h3 starts at r3 (600, 300), h4 at r1 (100, 300)
        self.assertEqual([float(r[k]) for k in ("d_px_top1", "d_px_correct", "d_px_own")], [0.0, 0.0, 500.0])
        for v, (corrected, harmed) in (("dist", (2, 0)), ("fused0", (1, 0)), ("fused0.05", (1, 0)), ("fused1", (2, 0)), ("fused8", (2, 0))):
            m = self.m(self.inv, "both", v)
            self.assertEqual((m["corrected"], m["harmed"]), (corrected, harmed), v)
        self.assertEqual(self.inv["summary"]["both"]["fused0"], self.inv["summary"]["both"]["mean"])
        lc = self.inv["lambda_choice"]                                                             # validation = v1: nets 1 / 1 / 2 / 2 -> the smaller lambda of the tie
        self.assertEqual((lc["lambda"], lc["net_by_lambda"]), (1.0, {"0": 1, "0.05": 1, "1": 2, "8": 2}))

    def test_gate_uses_the_first_candidate_crop_position_and_the_frame_gap(self):
        rows = {r["hypo"]: r for r in csv_rows(self.tmp / "hq" / "per_query.csv") if r["video"] == "v1"}
        # query h1: last crop at (0, 0); candidates' first crops: h1 unknown (allowed), h2 (30, 0) and h9 (20, 0) are beyond 3 + 40 / 30 = 4.33 m
        self.assertEqual((rows["1"]["top1_correct_gated"], rows["1"]["rank_first_correct_gated"]), ("0", ""))
        self.assertEqual((rows["2"]["top1_correct_gated"], rows["2"]["rank_first_correct_gated"]), ("1", "1"))     # query h2 at (4, 0): only h1 (unknown) is left

    def test_skipped_problems_and_the_reasons(self):
        st = {x["problem_id"]: x for x in self.inv["problem_status"]}
        self.assertEqual(sorted(st), ["p1", "p2", "p5", "p6"])
        self.assertEqual((st["p1"]["reason"], st["p2"]["reason"]), ("", ""))
        self.assertEqual(st["p5"]["reason"], "no post-event track: no crop in frames 100..109")
        self.assertEqual(st["p6"]["reason"], "no post-event track: no crop in frames 14..23")
        res = self.go("hq_off", direction="history_query", post_offset=1, post_frames=1, queries="all")    # frame 11 only: h1 q2, h2 q4, h9 q6 are the candidates
        st = {x["problem_id"]: x for x in res["problem_status"]}
        self.assertEqual((st["p1"]["n_queries"], st["p1"]["n_gallery_tracks"]), (3, 3))              # queries all: h9 has a history track too

    def test_vanished_vehicle_is_own_absent_and_a_false_link_risk(self):
        res = self.go("hq12", direction="history_query", queries="all", post_offset=2, post_frames=1)   # frame 12: candidates h1 (q8 GT 9) and h2 (q7, no GT); h9 is gone
        rows = {r["hypo"]: r for r in csv_rows(self.tmp / "hq12" / "per_query.csv")}
        self.assertEqual({k: (r["own_status"], r["scored"], r["no_candidate_reason"]) for k, r in rows.items()},
                         {"1": ("own_wrong", "0", "identity not in post-event crops"), "2": ("own_wrong", "0", "identity not in post-event crops"),
                          "9": ("own_absent", "0", "identity not in post-event crops")})
        self.assertEqual(res["unscored"]["both"], {"no_gt": 0, "no_correct_track": 3, "new_vehicle": 1, "no_correct_other": 2, "total": 3})
        self.assertEqual(res["correctability"]["reid"]["identity_not_in_post_event"], 3)
        self.assertIn("vanished", (self.tmp / "hq12" / "report.md").read_text(encoding="utf-8"))

    def test_report_top_block_outcomes_and_problem_list(self):
        r = (self.tmp / "hq" / "report.md").read_text(encoding="utf-8")
        self.assertLess(r.index("## Accuracy of the correction"), r.index("## Decisions"))
        self.assertNotIn("## By frame offset", r)
        self.assertNotIn("## Per frame offset", r)
        a = self.inv["accuracy"]["reid"]
        both = a["all"]["both"]                                                                      # p1: h1 corrected + h2 wrong -> partly; p2: tracker right and kept -> no tracker error
        self.assertEqual((both["problems"], both["partly correctable"], both["no tracker error"], both["fully correctable"], both["harmed"]), (2, 1, 1, 0, 0))
        self.assertEqual((both["upper_bound"], both["achieved"], both["achieved_incl_partly"]), (1.0, 0.0, 1.0))
        t = a["test"]["both"]
        self.assertEqual((t["problems"], t["no tracker error"], t["achieved"]), (1, 1, None))
        self.assertEqual((a["all"]["swap"]["partly correctable"], a["all"]["switch"]["no tracker error"]), (1, 1))
        f = self.inv["accuracy"]["fused"]["all"]["both"]                                              # lambda* = 1: both queries of p1 are put right
        self.assertEqual((f["fully correctable"], f["no tracker error"], f["achieved"]), (1, 1, 1.0))
        self.assertIn("| all | both | 2 | 0 | 1 | 0 | 0 | 1 | 0 | 100.0% | 0.0% (n=1) | 100.0% |", r)
        po = {(x["variant"], x["problem_id"]): x for x in csv_rows(self.tmp / "hq" / "problem_outcomes.csv")}
        self.assertEqual((po[("reid", "p1")]["outcome"], po[("reid", "p1")]["errors"], po[("reid", "p1")]["fixed"]), ("partly correctable", "2", "1"))
        self.assertIn("re-ID top-1 right for 1 of 2 tracker errors, wrong for the rest (correct track at rank 2)", po[("reid", "p1")]["reason"])
        self.assertEqual((po[("fused", "p1")]["outcome"], po[("reid", "p2")]["outcome"], po[("reid", "p2")]["sheet"]), ("fully correctable", "no tracker error", ""))
        self.assertIn("## Problem list: corrected and not corrected problems", r)
        self.assertIn("| p1 | v1 | validation | swap | 10 | partly corrected |", r)
        self.assertIn("## Keypoints", r)
        self.assertEqual(list(csv_rows(self.tmp / "hq" / "per_problem.csv")[0])[:7], ["video", "set", "problem_id", "type", "T", "hypo", "n_post_crops"])
        self.assertEqual(len(csv_rows(self.tmp / "hq" / "per_problem.csv")), 3)                       # the queries are the track-level queries
        self.assertEqual(json.loads((self.tmp / "hq" / "metrics.json").read_text())["accuracy"]["reid"]["all"]["both"]["problems"], 2)
        self.assertEqual(yaml.safe_load((self.tmp / "hq" / "config.yaml").read_text())["direction"], "history_query")

    def test_post_query_report_has_the_same_block_and_the_post_query_outcomes(self):
        r = (self.tmp / "pq" / "report.md").read_text(encoding="utf-8")
        self.assertLess(r.index("## Accuracy of the correction"), r.index("## Decisions"))
        a = self.pq["accuracy"]["reid"]
        self.assertEqual((a["all"]["both"]["problems"], a["all"]["both"]["fully correctable"], a["all"]["both"]["partly correctable"], a["all"]["both"]["achieved"]), (2, 1, 1, 0.5))
        self.assertEqual((a["test"]["both"]["problems"], a["test"]["both"]["achieved"]), (1, 1.0))
        po = {(x["variant"], x["problem_id"]): x for x in csv_rows(self.tmp / "pq" / "problem_outcomes.csv")}
        self.assertEqual((po[("reid", "p1")]["outcome"], po[("reid", "p2")]["outcome"]), ("partly correctable", "fully correctable"))
        self.assertEqual(self.pq["problems_skipped"], 2)

    def test_crops_without_keypoints_are_counted_and_nothing_crashes(self):
        k = self.inv["keypoints"]
        self.assertEqual((k["crops"], k["crops_no_keypoints"]), (22, 22))                              # the fixture has no keypoint information at all
        self.assertEqual((k["same_vehicle"]["n"], k["different_vehicle"]["n"], k["auc"]), (0, 0, None))
        self.assertEqual(k["by_kp_rate_correct"]["unknown"]["n_scored"], 3)
        r = (self.tmp / "hq" / "report.md").read_text(encoding="utf-8")
        self.assertIn("Crops without keypoint information: 22 of 22", r)
        row = self.q()[("v1", "1")]
        self.assertEqual([row[c] for c in rv.KP_KEYS], [""] * 6)
        self.assertEqual(self.pq["keypoints"]["crops_no_keypoints"], 22)

    def test_both_directions_into_two_folders_with_a_comparison(self):
        res = self.go("both", direction="both", lambdas=LAMS)
        self.assertEqual(res["direction"], "both")
        for d in rv.DIRECTIONS:
            self.assertTrue((self.tmp / "both" / d / "report.md").is_file(), d)
            self.assertTrue((self.tmp / "both" / d / "per_query.csv").is_file(), d)
        self.assertEqual(res["history_query"]["summary"], self.inv["summary"])                         # the same numbers as the single runs
        self.assertEqual(res["post_query"]["summary"], self.pq["summary"])
        r = (self.tmp / "both" / "report.md").read_text(encoding="utf-8")
        self.assertIn("# Recovery evaluation: both directions", r)
        self.assertIn("[`post_query/report.md`](post_query/report.md)", r)
        self.assertIn("| post_query | all | 2 | 1 | 1 | 0 | 0 | 0 | 0 | 100.0% | 50.0% | 100.0% | 8 | 75.0% (n=8) | 5 | 0 |", r)
        self.assertIn("| history_query | all | 2 | 0 | 1 | 0 | 0 | 1 | 0 | 100.0% | 0.0% | 100.0% | 3 | 66.7% (n=3) | 1 | 0 |", r)
        self.assertIn("| history_query | test | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 100.0% | n/a | n/a | 1 | 100.0% (n=1) | 0 | 0 |", r)
        self.assertEqual(yaml.safe_load((self.tmp / "both" / "config.yaml").read_text())["direction"], "both")
        h = rv.headline(res)
        self.assertIn("== post_query ==\n[post_query] problems, all videos:", h)
        self.assertIn("== history_query ==\n[history_query] problems, all videos:", h)
        with self.assertRaises(SystemExit):
            self.go("both", direction="both")
        with self.assertRaises(SystemExit):
            self.go("bad_dir", direction="sideways")

    def test_both_with_no_sheets_says_why_and_the_cli_takes_the_option(self):
        res = self.go("both2", direction="both", sheets=False)
        self.assertEqual(rv.no_sheets_line(res["sheets"]), "no sheets written, reason: `--no-sheets`")
        self.assertIn("- history_query: no sheets written, reason: `--no-sheets`", (self.tmp / "both2" / "report.md").read_text(encoding="utf-8"))
        argv = ["--dataset", str(self.data), "--templates", str(self.tdir), "--out", str(self.tmp / "cli"), "--no-plots", "--no-sheets", "--direction", "history_query"]
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            rv.main(argv)
        self.assertIn("no sheets written, reason: `--no-sheets`", out.getvalue())
        self.assertIn("[history_query] problems, all videos: n=2", out.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                rv.main(["--help"])
            with self.assertRaises(SystemExit):
                rv.main(argv[:-1] + ["sideways"])
        self.assertIn("--direction {post_query,history_query,both}", out.getvalue() + "")


class InverseSheetsTest(Base):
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

    def test_sheets_index_counts_and_paths_in_the_report(self):
        res = self.go("shi", sheets=True, direction="history_query", videos_dir=self.vdir, annotation_dir=self.adir)
        d = self.tmp / "shi" / "sheets"
        self.assertEqual(sorted(p.name for p in d.glob("*/*.jpg")), ["p1.jpg", "p2.jpg"])
        img = cv2.imread(str(d / "v1" / "p1.jpg"))
        self.assertIsNotNone(img)
        self.assertGreater(img.shape[0], 400)
        md = (d / "v1" / "index.md").read_text(encoding="utf-8")
        self.assertIn("Direction history_query", md)
        self.assertIn("| [p1](p1.jpg) | swap | 10 | [1, 2] | [1, 2] | 2 | 2 | 0 | 1 | 1 | 0 | 3 | - |", md)         # queries 2, scored 2, tracker right 0, top-1 right 1, corrected 1
        self.assertIn("| [p2](p2.jpg) | switch | 10 | [3, 4] | [7] | 1 | 1 | 1 | 1 | 0 | 0 | 2 | - |", (d / "v2" / "index.md").read_text(encoding="utf-8"))
        self.assertEqual(res["sheets"]["n"], 2)
        r = (self.tmp / "shi" / "report.md").read_text(encoding="utf-8")
        self.assertIn("| [sheets/v1/p1.jpg](sheets/v1/p1.jpg) |", r)                                  # the path of the sheet is in the problem list
        po = {x["problem_id"]: x for x in csv_rows(self.tmp / "shi" / "problem_outcomes.csv") if x["variant"] == "reid"}
        self.assertEqual((po["p1"]["sheet"], po["p2"]["sheet"]), ("sheets/v1/p1.jpg", "sheets/v2/p2.jpg"))
        self.assertTrue((self.tmp / "shi" / po["p1"]["sheet"]).is_file())
        self.assertNotIn("no sheets written", r)

    def test_no_sheets_line_in_every_mode(self):
        res = self.go("shi2", sheets=False, direction="history_query")
        self.assertIn("no sheets written, reason: `--no-sheets`", (self.tmp / "shi2" / "report.md").read_text(encoding="utf-8"))
        res = self.go("shi3", sheets=True, direction="history_query", post_offset=100)                    # nothing 100 frames after T: every problem is skipped
        self.assertIn("no sheets written, reason: 4 problems with an event frame, all skipped: no history track of the involved hypotheses or no post-event crop",
                      (self.tmp / "shi3" / "report.md").read_text(encoding="utf-8"))
        with mock.patch.object(rv.recovery_sheets, "write_video_sheets", side_effect=RuntimeError("cannot write")):
            self.go("shi4", sheets=True, direction="history_query")
        self.assertIn("no sheets written, reason: write errors (v1: cannot write; v2: cannot write)", (self.tmp / "shi4" / "report.md").read_text(encoding="utf-8"))
        res = self.go("shi5", sheets=True, direction="history_query", max_sheets=1)
        self.assertEqual((res["sheets"]["n"], res["sheets"]["dropped"]), (1, 1))
        res = self.go("shi6", sheets=True, direction="both", max_sheets=1)                                # budget per direction
        self.assertEqual((res["sheets"]["n"], res["sheets"]["dropped"]), (2, 2))
        res = self.go("shi7", sheets=True, direction="both", post_offset=100)
        self.assertIn("no sheets written, reason: 8 problems with an event frame, all skipped", rv.no_sheets_line(res["sheets"]))

    def test_post_query_sheet_without_keypoints_is_unchanged(self):
        self.go("shi8", sheets=True)
        self.assertEqual(sorted(p.name for p in (self.tmp / "shi8" / "sheets").glob("*/*.jpg")), ["p1.jpg", "p2.jpg"])
        job = rv.sheet_job(rv.load_ctx(self.data, "v1", next((self.tdir / "validation").glob("v1.npz")), "validation/v1"),
                           {"problem_id": "p1", "type": "swap", "frame": 10, "hypo_ids": [1, 2], "gt_ids": [1, 2]},
                           {"queries": "involved", "offset": 0, "post": 10, "window": 60, "parts": 3, "per_part": 2, "direction": "post_query"},
                           3.0, 40.0, 2, None, 100.0, None)
        lay = rs.sheet_layout(job["prob"], job["tracks"], job["blocks"], "v1", "m", {"queries": "involved", "offset": 0, "post": 10, "window": 60, "parts": 3,
                                                                                    "per_part": 2})
        self.assertFalse(lay["kp"])
        self.assertTrue(all(r["kp"]["rate"].shape == (3,) for b in job["blocks"] for r in b["rows"]))      # keypoints are computed (all nan here), only not drawn
        self.assertTrue(all(np.isnan(r["kp"]["rate"]).all() for b in job["blocks"] for r in b["rows"]))


def with_keypoints(tracks, kp):
    """Add the `keypoints` of crop name -> visible indices (None = leave the crop without keypoint information)."""
    for _, items in tracks.values():
        for c, _e in items:
            idx = kp.get(Path(c["crop_file"]).stem)
            if idx is not None:
                c["keypoints"] = {"n_total": 31, "n_visible": len(idx), "visible_indices": list(idx)}
    return tracks


class KeypointRunTest(unittest.TestCase):
    """The fixture v1 (swap p1 at T = 10) with visible keypoints (v1 only; the q8 crop has no keypoint information):
    a7 a8 {0 1 2 3}, a9 {0 1 2} (h1 history), b7 b8 b9 {4 5 6 7} (h2), z9 {0 1} (h9); q1 {4 5 6}, q2 {4 5}, q3 {0 1 2 3}, q4 {0 1 2}, q5 q6 {0 1}, q7 {0 1 2 3}, q8 none.
    post_query, query q1 {4 5 6} (h1): against h1's three history crops shared 0, union 7 / 7 / 6 -> rate 0 (own); against h2 {4 5 6 7} shared 3 union 4 each -> .75 (top-1 and
    the correct track, GT "2"); n_vis_q 3, n_vis of h2 4.
    history_query, query h1 (sampled a7 a8 a9, n_vis 4, 4, 3 -> 3.667): candidate h2 (q3 q4 q7) pairs: a7: shared 4 3 4, a8 the same, a9 shared 3 3 3 over unions 4 4 4 / 4 4 4 / 3 3 4 ->
    shared 31 of union 35 = .886 (the correct track and top-1); candidate h1 (q1 q2): shared 0 -> 0 (own); candidate h9 {0 1}: shared 12 of union 22 = .545.
    Query h2 (b7 b8 b9 {4 5 6 7}): candidate h1 q1 (shared 3 union 4) q2 (2 / 4), q8 excluded -> 15 / 24 = .625 (the correct candidate, GT "2"), h2 and h9 share nothing -> 0.
    same-vehicle pairs .886 and .625, different-vehicle pairs 0, .545, 0, 0 -> AUC 1.0 (it would be .875 if q8 counted as {4}: .5 < .545)."""

    KP = {"a7": (0, 1, 2, 3), "a8": (0, 1, 2, 3), "a9": (0, 1, 2), "b7": (4, 5, 6, 7), "b8": (4, 5, 6, 7), "b9": (4, 5, 6, 7), "z9": (0, 1),
          "q1": (4, 5, 6), "q2": (4, 5), "q3": (0, 1, 2, 3), "q4": (0, 1, 2), "q5": (0, 1), "q6": (0, 1), "q7": (0, 1, 2, 3)}

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="probex_kp_"))
        cls.data, cls.tdir = cls.tmp / "ts", cls.tmp / "t"
        emb = write_video(cls.data, "v1", with_keypoints(boxed(SPEC1), cls.KP), PROBLEMS1, with_images=True)
        write_templates(cls.data, cls.tdir, "v1", emb, split="validation")
        with contextlib.redirect_stderr(io.StringIO()):
            cls.hq = rv.run(cls.data, cls.tdir, cls.tmp / "hq", sheets=False, direction="history_query", lambdas=LAMS)
            cls.pq = rv.run(cls.data, cls.tdir, cls.tmp / "pq", sheets=True, lambdas=LAMS)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_post_query_columns(self):
        q = {(r["frame"], r["hypo"]): r for r in csv_rows(self.tmp / "pq" / "per_query.csv")}
        r = q[("10", "1")]
        self.assertEqual([float(r[k]) for k in rv.KP_KEYS], [3.0, 4.0, 4.0, 0.75, 0.75, 0.0])
        self.assertEqual((r["top1_hypo"], r["correct_hypo"], r["own_status"]), ("2", "2", "own_wrong"))
        r8 = q[("12", "1")]                                                                         # q8 has no keypoints: its columns are empty, the row is still there
        self.assertEqual([r8[k] for k in ("n_vis_q", "kp_rate_top1", "kp_rate_correct", "kp_rate_own")], [""] * 4)
        g = {(x["problem_id"], x["hypo"]): x for x in csv_rows(self.tmp / "pq" / "gallery.csv")}[("p1", "1")]
        self.assertEqual((g["n_vis_mean"], g["n_vis_parts"], g["anchor_crop_uid"]), ("3.67", "4.0;4.0;3.0", "v1/crops/a9.jpg"))
        k = self.pq["keypoints"]
        self.assertEqual((k["crops"], k["crops_no_keypoints"]), (15, 1))

    def test_history_query_columns_and_pair_statistics(self):
        q = {r["hypo"]: r for r in csv_rows(self.tmp / "hq" / "per_query.csv")}
        r = q["1"]
        for key, want in zip(rv.KP_KEYS, [11 / 3, 11 / 3, 11 / 3, 31 / 35, 31 / 35, 0.0]):
            self.assertAlmostEqual(float(r[key]), want, places=4, msg=key)
        r = q["2"]                                                                                  # correct candidate h1: q8 (no keypoints) is excluded; n_vis of h1 = mean(3, 2)
        self.assertEqual((r["top1_hypo"], r["correct_hypo"]), ("9", "1"))
        self.assertAlmostEqual(float(r["kp_rate_correct"]), 15 / 24, places=4)
        self.assertAlmostEqual(float(r["n_vis_g_correct"]), 2.5, places=4)
        self.assertEqual((float(r["kp_rate_top1"]), float(r["kp_rate_own"])), (0.0, 0.0))
        k = self.hq["keypoints"]
        self.assertEqual((k["same_vehicle"]["n"], k["different_vehicle"]["n"], k["pairs"], k["pairs_no_keypoints"]), (2, 4, 6, 0))
        self.assertAlmostEqual(k["same_vehicle"]["mean"], (31 / 35 + 15 / 24) / 2, places=5)
        self.assertAlmostEqual(k["different_vehicle"]["mean"], (12 / 22) / 4, places=5)
        self.assertEqual(k["auc"], 1.0)
        self.assertEqual({b: (x["n_scored"], x["top1_correct"], x["corrected"], x["harmed"]) for b, x in k["by_kp_rate_correct"].items()},
                         {">=75 %": (1, 1, 1, 0), "50-75 %": (1, 0, 0, 0)})
        self.assertEqual({b: (x["n_scored"], x["top1_correct"]) for b, x in k["by_min_n_vis"].items()}, {"0-5": (2, 1)})        # min(3.67, 3.67) -> 3, min(4, 2.5) -> 2
        self.assertAlmostEqual(k["kp_rate_top1_correct"]["mean"], 31 / 35, places=5)
        self.assertEqual((k["kp_rate_top1_wrong"]["n"], k["kp_rate_top1_wrong"]["mean"]), (1, 0.0))

    def test_report_section_and_plot(self):
        r = (self.tmp / "hq" / "report.md").read_text(encoding="utf-8")
        self.assertIn("Crops without keypoint information: 1 of 15.", r)
        self.assertIn("| same vehicle (correct candidate) | 2 |", r)
        self.assertIn("AUC of kp_rate for same vs different vehicle: **1.0000**", r)
        self.assertIn("| >=75 % | 1 | 0 | 1 | 100.0% | 1 | 0 |", r)
        self.assertIsNotNone(cv2.imread(str(self.tmp / "hq" / "plots" / "keypoints.png")))
        self.assertIsNotNone(cv2.imread(str(self.tmp / "pq" / "plots" / "keypoints.png")))
        self.assertIn("## Keypoints", (self.tmp / "pq" / "report.md").read_text(encoding="utf-8"))

    def test_sheets_show_kp_in_every_cell_and_nvis_under_every_thumbnail(self):
        ctx = rv.load_ctx(self.data, "v1", next((self.tdir / "validation").glob("v1.npz")), "validation/v1")
        sp = {"queries": "involved", "offset": 0, "post": 10, "window": 60, "parts": 3, "per_part": 2}
        prob = {"problem_id": "p1", "type": "swap", "frame": 10, "hypo_ids": [1, 2], "gt_ids": [1, 2]}
        for direction in rv.DIRECTIONS:
            job = rv.sheet_job(ctx, prob, {**sp, "direction": direction}, 3.0, 40.0, 6, None, 100.0, None)
            lay = rs.sheet_layout(prob, job["tracks"], job["blocks"], "v1", "m", {**sp, "direction": direction})
            self.assertTrue(lay["kp"])
            texts = [t["text"] for t in rs.sheet_geometry(lay, 0)["texts"]]
            self.assertEqual(sum(t.startswith("kp ") for t in texts), sum(len(b["rows"]) for b in lay["blocks"]) * len(job["tracks"]))
            self.assertEqual(sum(t.startswith("nvis ") for t in texts), sum(len(t.parts) for t in job["tracks"]))
        job = rv.sheet_job(ctx, prob, {**sp, "direction": "history_query"}, 3.0, 40.0, 6, None, 100.0, None)
        row = job["blocks"][0]["rows"][0]                                                           # query h1 against h1 / h2 / h9: kp 0 (mean union 37/6), 31/35 (mean 3.4 / 3.9), 12/22 (mean 2 / 3.7)
        self.assertEqual(row["n_vis_text"], "n_vis s:4 m:4 e:3")
        lay = rs.sheet_layout(prob, job["tracks"], job["blocks"], "v1", "m", {**sp, "direction": "history_query"})
        self.assertEqual([c["kp"] is not None for c in lay["blocks"][0]["rows"][0]["cells"]], [True] * 3)
        self.assertEqual([rs.kp_text(c["kp"]) for c in lay["blocks"][0]["rows"][0]["cells"]], ["kp 0/6 (0%)", "kp 3/4 (89%)", "kp 2/4 (55%)"])
        img = cv2.imread(str(self.tmp / "pq" / "sheets" / "v1" / "p1.jpg"))
        self.assertIsNotNone(img)


if __name__ == "__main__":
    unittest.main()


class NonInvolvedQueriesTest(unittest.TestCase):
    """A mini video v1 (validation): h1 history a8 (GT 1, E0), a9 (GT 2, E1) = a tied (mixed) track with identity "1"; post-event (T = 10) z10 (h9, GT 1) and
    n10 (h8, no GT); visible keypoints a8 a9 z10 {0 1}, n10 {2}. Problems: pa swap [h1], pb swap [h9].
    --post-queries all, post_query: pa has post crops (z10, n10) only of non-involved hypotheses -> no track-level query -> a listed skipped problem (crop-level rows stay);
    pb (h9 has z10) is evaluated: one track row (h9).
    history_query + all: the history tracks are h1 only (h9, h8 have no history). pa: h1 involved -> track row; pb (involved h9): h1 is a non-involved query: a crop-level
    row only, no track row, skipped problem; so per_problem.csv has one row (pa, h1) and one problem in the accuracy table in both directions.
    clean: the query track of h1 is mixed (tie 1 / 2), so its query row is not clean although the correct candidate h9 is not mixed.
    kp: query h1 against h9 (same vehicle: shared 2 of union 2) and h8 (no GT: neither same nor different vehicle) -> same n 1, different n 0."""

    SPEC = {"a8": (1, 8, "1", E0, (0, 0)), "a9": (1, 9, "2", E1, (0, 0)), "z10": (9, 10, "1", Z, (20, 0)), "n10": (8, 10, None, E2, (10, 0))}
    KP = {"a8": (0, 1), "a9": (0, 1), "z10": (0, 1), "n10": (2,)}
    PROBS = [{"problem_id": "pa", "type": "swap", "frame": 10, "hypo_ids": [1], "gt_ids": [1], "note": None},
             {"problem_id": "pb", "type": "swap", "frame": 10, "hypo_ids": [9], "gt_ids": [1], "note": None}]

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="probex_ni_"))
        cls.data, cls.tdir = cls.tmp / "ts", cls.tmp / "t"
        emb = write_video(cls.data, "v1", with_keypoints(spec_tracks(cls.SPEC), cls.KP), cls.PROBS, with_images=True)
        write_templates(cls.data, cls.tdir, "v1", emb, split="validation")
        with contextlib.redirect_stderr(io.StringIO()):
            for name, d, qs in (("hq", "history_query", "all"), ("pq", "post_query", "all"), ("hi", "history_query", "involved")):
                setattr(cls, name, rv.run(cls.data, cls.tdir, cls.tmp / name, sheets=False, make_plots=False, direction=d, queries=qs))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def reasons(self, res):
        return {p["problem_id"]: p["reason"] for p in res["problem_status"]}

    def test_history_query_all_judges_only_the_involved_hypotheses(self):
        self.assertEqual([(r["problem_id"], r["hypo"]) for r in csv_rows(self.tmp / "hq" / "per_problem.csv")], [("pa", "1")])
        self.assertEqual(sorted((r["problem_id"], r["hypo"]) for r in csv_rows(self.tmp / "hq" / "per_query.csv")), [("pa", "1"), ("pb", "1")])   # pb: crop-level only
        self.assertEqual(self.reasons(self.hq), {"pa": "", "pb": "no track-level query: no history track of the involved hypotheses"})
        self.assertEqual((self.hq["problems_skipped"], self.hq["accuracy"]["reid"]["all"]["both"]["problems"]), (1, 1))
        self.assertEqual(self.hq["track_level"]["both"]["n"], 1)
        self.assertEqual(len(csv_rows(self.tmp / "hq" / "problem_outcomes.csv")), 2)                 # reid + fused rows of the one problem

    def test_post_query_all_lists_a_problem_without_a_track_level_query_as_skipped(self):
        self.assertEqual([(r["problem_id"], r["hypo"]) for r in csv_rows(self.tmp / "pq" / "per_problem.csv")], [("pb", "9")])
        self.assertEqual(self.reasons(self.pq), {"pa": "no track-level query: no post-event crop of the involved hypotheses", "pb": ""})
        self.assertEqual((self.pq["problems_skipped"], self.pq["accuracy"]["reid"]["all"]["both"]["problems"]), (1, 1))
        self.assertEqual(sorted((r["problem_id"], r["hypo"]) for r in csv_rows(self.tmp / "pq" / "per_query.csv")), [("pa", "8"), ("pa", "9"), ("pb", "8"), ("pb", "9")])
        self.assertIn("| v1 | pa | swap | 10 | [1] | no track-level query", (self.tmp / "pq" / "report.md").read_text(encoding="utf-8").replace("  ", " "))

    def test_clean_leaves_out_a_mixed_query_track(self):
        q = {r["problem_id"]: r for r in csv_rows(self.tmp / "hi" / "per_query.csv")}["pa"]
        self.assertEqual((q["query_mixed"], q["query_gt"], q["scored"], q["correct_mixed"], q["clean"]), ("1", "1", "1", "0", "0"))
        self.assertEqual(self.hi["summary"]["both"]["mean"]["none"]["n_scored"], 1)

    def test_kp_different_vehicle_pairs_exclude_candidates_without_gt(self):
        k = self.hi["keypoints"]
        self.assertEqual((k["same_vehicle"]["n"], k["different_vehicle"]["n"], k["pairs"]), (1, 0, 2))
        self.assertEqual(k["same_vehicle"]["mean"], 1.0)
        self.assertIn("candidates without a GT identity are in neither class", (self.tmp / "hi" / "report.md").read_text(encoding="utf-8"))

    def test_both_mode_cli_prints_one_no_sheets_line_per_direction(self):
        argv = ["--dataset", str(self.data), "--templates", str(self.tdir), "--out", str(self.tmp / "cli"), "--no-plots", "--no-sheets", "--direction", "both"]
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            rv.main(argv)
        lines = out.getvalue().splitlines()
        self.assertIn("[post_query] no sheets written, reason: `--no-sheets`", lines)
        self.assertIn("[history_query] no sheets written, reason: `--no-sheets`", lines)
