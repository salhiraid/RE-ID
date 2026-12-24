"""GT labels: positives are pairs of the same identity_id (identity_id of the track, else tracklet_id); reported when missing."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reid_data import load_dataset_with_info  # noqa: E402
from reid_eval.accumulate import VideoMeta, accumulate_video  # noqa: E402
from reid_eval.bins import Bins  # noqa: E402


def _crops(prefix, n):
    return [{"crop_file": f"crops/{prefix}/{k:06d}.jpg", "frame": 10 * k + (1 if prefix == "b" else 0)} for k in range(1, n + 1)]


class IdentityLabelTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        folder = Path(self.tmp.name) / "videos" / "v0"
        folder.mkdir(parents=True)
        tracks = [
            # the tracker split one vehicle into two tracklets: same identity_id -> positives across tracklets
            {"track_id": 1, "tracklet_id": "v0_t1", "identity_id": "carA", "crops": _crops("a", 3)},
            {"track_id": 2, "tracklet_id": "v0_t2", "identity_id": "carA", "crops": _crops("b", 2)},
            # no identity_id: tracklet_id is the identity
            {"track_id": 3, "tracklet_id": "v0_t3", "crops": _crops("c", 2)},
            # neither identity_id nor tracklet_id: reported, default id used
            {"track_id": 4, "crops": _crops("d", 2)},
        ]
        (folder / "meta.json").write_text(json.dumps({"video_id": "v0", "n_crops": 9, "tracks": tracks}))

    def tearDown(self):
        self.tmp.cleanup()

    def test_old_view_angle_is_reported(self):
        path = Path(self.tmp.name) / "videos" / "v0" / "meta.json"
        meta = json.loads(path.read_text())
        for version, old in (("0.1.0", True), ("0.2.0", False), (None, False)):
            path.write_text(json.dumps({**meta, "crop_params": {"generator_version": version}}))
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                _, infos = load_dataset_with_info(self.tmp.name, verbose=False, check_files=False, sample_images=0)
            self.assertEqual((infos["v0"].old_view_angle, "view_azimuth_deg" in err.getvalue()), (old, old))

    def test_identity_is_track_identity_else_tracklet(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            recs, infos = load_dataset_with_info(self.tmp.name, verbose=False, check_files=False, sample_images=0)
        by = {(r.tracklet_id, r.frame): r.identity_id for r in recs}
        self.assertEqual({r.identity_id for r in recs if r.tracklet_id in ("v0_t1", "v0_t2")}, {"carA"})
        self.assertEqual({r.identity_id for r in recs if r.tracklet_id == "v0_t3"}, {"v0_t3"})
        self.assertEqual(infos["v0"].tracks_without_identity, (3, 4))
        self.assertEqual(infos["v0"].tracks_without_ids, (4,))
        self.assertIn("neither identity_id nor tracklet_id", err.getvalue())

    def test_positives_are_same_identity_pairs(self):
        with contextlib.redirect_stderr(io.StringIO()):
            recs, _ = load_dataset_with_info(self.tmp.name, verbose=False, check_files=False, sample_images=0)
        meta = VideoMeta.from_records(recs)
        bins = Bins.load(ROOT / "configs" / "bins_v3.yaml")
        emb = np.random.RandomState(1).normal(size=(len(recs), 8)).astype(np.float32)
        acc = accumulate_video(emb, meta, bins, np.zeros(len(bins.op_names)), device="cpu")
        n_pos_pairs = int(acc["score_pos"].size)
        n_neg_pairs = int(acc["score_neg"].size)
        # identities: carA has 5 crops (C(5,2)=10 pos), v0_t3 has 2 (1), v0_t4 has 2 (1) -> 12 positives; 9 crops -> 36 pairs, 24 negatives
        self.assertEqual(n_pos_pairs, 12)
        self.assertEqual(n_neg_pairs, 24)


if __name__ == "__main__":
    unittest.main()
