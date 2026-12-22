"""A swap's event frame T is the first frame with the NEW label: the label before T differs from the label at T, so history and
post-event identities differ in event_eval, temporal_eval --problems-only and recovery_eval (docs/PROBLEM_REID_V2.md section 6 item 0).

Tiny swap, one video, no images, 3-d embeddings E0 / E1:
  h1: frames 5-9 GT "10" (E0), frames 10-14 GT "20" (E1)      problem p1: swap, T = 10, last_old_frame 9, hypothesis 1
  h2: frames 5-14 GT "20" (E1)                                 the vehicle that h1 swapped into
  h3: frame 10 only, GT "10" (E0)                              the vehicle that h1 had before: a positive at T for the history of h1
"""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from problem_extractor import event_eval as ee
from problem_extractor import recovery_eval as rv
from problem_extractor import temporal_eval as te
from problem_extractor.tests.test_event_eval import crop, write_templates, write_video
from problem_extractor.tests.test_temporal_eval import csv_rows

E0, E1 = [1, 0, 0], [0, 1, 0]
PROBLEM = {"problem_id": "p1", "type": "swap", "frame": 10, "last_old_frame": 9, "hypo_ids": [1], "gt_ids": [10, 20], "note": None,
           "history": {"1": {"kalman_pred_box": None, "lost_frames": [], "frames_with_box": []}},
           "event_check": {"label_before": "10", "label_after": "20", "status": "label_change"}}


def tracks():
    return {"1_s1": (1, [crop(1, f, "10", E0) for f in range(5, 10)]),
            "1_s2": (1, [crop(1, f, "20", E1) for f in range(10, 15)]),
            "2": (2, [crop(2, f, "20", E1) for f in range(5, 15)]),
            "3": (3, [crop(3, 10, "10", E0)])}


class SwapEventFrameTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="probex_swapT_"))
        cls.data, cls.tdir = cls.tmp / "ts", cls.tmp / "t"
        emb = write_video(cls.data, "v1", tracks(), [PROBLEM], with_images=False)
        write_templates(cls.data, cls.tdir, "v1", emb, split="validation")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_event_eval_history_identity_differs_from_the_crop_at_T(self):
        with contextlib.redirect_stdout(io.StringIO()):
            res = ee.run(self.data, self.tdir, self.tmp / "ev", sheets=False)
        rows = csv_rows(self.tmp / "ev" / "event_results.csv")
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual((r["identity"], r["n_query_crops"], r["last_frame"], r["event_status"]), ("10", "5", "9", "label_change"))   # history = frames 5..9
        self.assertEqual(r["own_at_T_is_positive"], "False")             # the crop of h1 at T has GT 20, not the history identity
        self.assertEqual(r["status"], "scored")                          # the positive at T is h3 (GT 10)
        self.assertIn("events whose labels do not change at T: 0 (none)", (self.tmp / "ev" / "report.md").read_text(encoding="utf-8"))
        self.assertEqual(res["n_problems"], 1)

    def test_temporal_problems_only_own_track_pairs_across_T_are_negative(self):
        with contextlib.redirect_stderr(io.StringIO()):
            res = te.run(self.data, self.tdir, self.tmp / "te", max_lag=3, d_bins=(1, 5), problems_only=True, sheets=False, make_plots=False)
        lag1 = res["by_type"]["swap"]["total"]["scopes"]["all"]["per_lag"][0]      # query: h1 at frame 9 (GT 10); gallery: h1 (20), h2 (20), h3 (10) at T
        self.assertEqual((lag1["n_queries"], lag1["n_pos"], lag1["n_neg"], lag1["own_pos"], lag1["own_neg"]), (1, 1, 2, 0, 1))
        self.assertIn("events whose labels do not change at T: 0 (none)", (self.tmp / "te" / "report.md").read_text(encoding="utf-8"))

    def test_recovery_history_gt_differs_from_the_post_event_gt(self):
        with contextlib.redirect_stderr(io.StringIO()):
            rv.run(self.data, self.tdir, self.tmp / "rv", sheets=False, make_plots=False, lambdas=(0.0,), make_correctability=False)
        q = csv_rows(self.tmp / "rv" / "per_query.csv")
        self.assertEqual([(r["hypo"], r["frame"], r["offset"]) for r in q][:2], [("1", "10", "0"), ("1", "11", "1")])
        self.assertEqual({r["own_status"] for r in q}, {"own_wrong"})    # the history track of h1 is GT 10, its post-event crops are GT 20
        self.assertEqual({r["verdict"] for r in q}, {"CORRECTED"})       # h2 (GT 20) has the post-event identity and wins
        self.assertIn("events whose labels do not change at T: 0 (none)", (self.tmp / "rv" / "report.md").read_text(encoding="utf-8"))

    def test_recovery_history_query_direction_own_post_track_is_wrong(self):
        with contextlib.redirect_stderr(io.StringIO()):
            rv.run(self.data, self.tdir, self.tmp / "rvh", sheets=False, make_plots=False, lambdas=(0.0,), make_correctability=False,
                   direction="history_query")
        q = csv_rows(self.tmp / "rvh" / "per_query.csv")
        self.assertEqual([(r["hypo"], r["query_gt"], r["own_status"], r["top1_hypo"], r["verdict"]) for r in q],
                         [("1", "10", "own_wrong", "3", "CORRECTED")])    # query = history of h1 (GT 10); h1's post-event track is GT 20, h3 (GT 10) wins

    def test_a_swap_without_a_label_change_is_listed_in_each_report(self):
        bad = {**PROBLEM, "problem_id": "p9", "event_check": {"label_before": "10", "label_after": "10", "status": "no_change"}}
        emb = write_video(self.tmp / "ts2", "v1", tracks(), [bad], with_images=False)
        write_templates(self.tmp / "ts2", self.tmp / "t2", "v1", emb, split="validation")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ee.run(self.tmp / "ts2", self.tmp / "t2", self.tmp / "ev2", sheets=False)
            te.run(self.tmp / "ts2", self.tmp / "t2", self.tmp / "te2", max_lag=3, problems_only=True, sheets=False, make_plots=False)
            rv.run(self.tmp / "ts2", self.tmp / "t2", self.tmp / "rv2", sheets=False, make_plots=False, lambdas=(0.0,), make_correctability=False)
        for d in ("ev2", "te2", "rv2"):
            self.assertIn("events whose labels do not change at T: 1 (p9)", (self.tmp / d / "report.md").read_text(encoding="utf-8"), d)


if __name__ == "__main__":
    unittest.main()
