"""An empty validation/test set or a set with no positive or negative pairs must fail; calibration-less datasets still split."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from make_split import main as make_split  # noqa: E402
from reid_data import load_dataset_with_info  # noqa: E402
from reid_eval.split import calibration_warnings, pair_counts, split_problems  # noqa: E402
from reid_eval.synthetic import make_fake_dataset  # noqa: E402


class SplitGuardsTest(unittest.TestCase):
    def test_pair_counts(self):
        # use the loader's records of a synthetic dataset built in a temp dir
        with tempfile.TemporaryDirectory() as d:
            make_fake_dataset(Path(d) / "ds", n_videos=2, n_sites=1, tracklets=(3, 3), crops=(4, 4), seed=1)
            recs, _ = load_dataset_with_info(Path(d) / "ds", verbose=False, check_files=False, sample_images=0)
            pos, neg = pair_counts(recs)
            # 2 videos x 3 tracklets x 4 crops: positives 2*3*C(4,2)=36; negatives 2*(C(12,2)-3*6)=2*48=96
            self.assertEqual((pos, neg), (36, 96))

    def test_empty_or_pairless_sets_are_reported(self):
        with tempfile.TemporaryDirectory() as d:
            make_fake_dataset(Path(d) / "ds", n_videos=2, n_sites=1, tracklets=(3, 3), crops=(4, 4), seed=1)
            recs, _ = load_dataset_with_info(Path(d) / "ds", verbose=False, check_files=False, sample_images=0)
            vids = sorted({r.video_id for r in recs})
            probs = split_problems({"version": "t", "validation": [], "test": vids}, recs)
            self.assertEqual(len(probs), 1)
            self.assertIn("validation: the split has no videos", probs[0])
            # one tracklet per video: no positive pairs
            one = [r for r in recs if r.tracklet_id.endswith("_1") and r.video_id == vids[0]]
            probs = split_problems({"validation": [vids[0]], "test": [vids[1]]}, one)
            self.assertTrue(any("0 positive pairs" in p for p in probs))

    def test_make_split_exits_nonzero_and_writes_nothing_when_no_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            # 1 crop per tracklet: no tracklet has 2 crops, so nothing is eligible and the split would be empty
            make_fake_dataset(Path(d) / "ds", n_videos=4, n_sites=2, tracklets=(2, 2), crops=(1, 1), seed=2)
            out = Path(d) / "splits" / "eval_split_v1.json"
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = make_split(["--data", str(Path(d) / "ds"), "--n-val", "1", "--n-test", "1", "--out", str(out)])
            self.assertNotEqual(rc, 0)
            self.assertFalse(out.exists())
            self.assertIn("ERROR", err.getvalue())

    def test_calibration_missing_still_splits_and_says_which_bins(self):
        with tempfile.TemporaryDirectory() as d:
            make_fake_dataset(Path(d) / "ds", n_videos=8, n_sites=4, tracklets=(3, 4), crops=(8, 10), seed=3, calibration_every=2)
            out = Path(d) / "splits" / "eval_split_v1.json"
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = make_split(["--data", str(Path(d) / "ds"), "--n-val", "2", "--n-test", "3", "--out", str(out)])
            self.assertEqual(rc, 0)
            self.assertTrue(out.exists())
            self.assertIn("delta-position", err.getvalue())

    def test_calibration_warning_names_bins(self):
        infos = {"a": type("I", (), {"calibration_available": False})(), "b": type("I", (), {"calibration_available": True})()}
        w = calibration_warnings({"validation": ["a"], "test": ["b"]}, infos)
        self.assertEqual(len(w), 1)
        self.assertIn("delta-position", w[0])
        self.assertIn("delta-azimuth", w[0])


if __name__ == "__main__":
    unittest.main()
