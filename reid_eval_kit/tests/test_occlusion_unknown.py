"""Missing occlusion information is the 'unknown' occlusion bin, never 'both_visible' (loader, accumulator, bin labels)."""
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


def _write_dataset(root):
    """One video, one track, three crops: annotated, overlap-only, and no occlusion information at all."""
    folder = Path(root) / "videos" / "v0"
    folder.mkdir(parents=True)
    crops = [
        {"crop_file": "crops/t1/000001.jpg", "frame": 1, "occluded_annot": True},
        {"crop_file": "crops/t1/000002.jpg", "frame": 2, "overlap_by_closer_box": 0.1},
        {"crop_file": "crops/t1/000003.jpg", "frame": 3},
    ]
    meta = {"video_id": "v0", "n_crops": 3, "tracks": [{"track_id": 1, "tracklet_id": "v0_1", "identity_id": "car7", "crops": crops}]}
    (folder / "meta.json").write_text(json.dumps(meta))


class OcclusionUnknownTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        _write_dataset(cls.tmp.name)
        cls.recs, cls.infos = load_dataset_with_info(cls.tmp.name, verbose=False, check_files=False, sample_images=0)
        cls.bins = Bins.load(ROOT / "configs" / "bins_v3.yaml")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_loader_states(self):
        occ = {r.frame: (r.occluded, r.occlusion_source) for r in self.recs}
        self.assertEqual(occ[1], (True, "annotated"))
        self.assertEqual(occ[2], (False, "none"))          # overlap present and low: known visible
        self.assertEqual(occ[3], (None, "unknown"))         # nothing annotated: unknown, not visible

    def test_bin_labels(self):
        self.assertEqual(self.bins.labels("occlusion")[-1], "unknown")
        self.assertEqual(self.bins.cell_shape[2], 4)
        self.assertTrue(self.bins.is_unknown("occlusion", 3))
        self.assertFalse(self.bins.is_unknown("occlusion", 0))

    def test_pairs_with_unknown_crop_land_in_unknown_bin(self):
        meta = VideoMeta.from_records(self.recs)
        self.assertEqual(meta.occ_ok.tolist(), [True, True, False])
        emb = np.random.RandomState(0).normal(size=(3, 8)).astype(np.float32)
        acc = accumulate_video(emb, meta, self.bins, np.zeros(len(self.bins.op_names)), device="cpu")
        P1, A1, O4, K1 = self.bins.cell_shape
        occ_of_cell = (np.asarray(acc["cell_ids"]) // K1) % O4
        pairs_per_cell = acc["hist"].sum(axis=(1, 2))
        # 3 crops -> 3 pairs. Pairs (1,2) and (1,3)/(2,3) involve crop 3 (unknown) or are both known.
        self.assertEqual(int(pairs_per_cell.sum()), 3)
        unknown_pairs = int(pairs_per_cell[occ_of_cell == 3].sum())
        known_pairs = int(pairs_per_cell[occ_of_cell != 3].sum())
        self.assertEqual(unknown_pairs, 2)   # (1,3) and (2,3)
        self.assertEqual(known_pairs, 1)     # (1,2): one annotated occluded crop, so 'one_occluded'
        self.assertEqual(int(pairs_per_cell[occ_of_cell == 1].sum()), 1)


if __name__ == "__main__":
    unittest.main()
