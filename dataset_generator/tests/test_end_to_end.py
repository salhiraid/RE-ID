"""End-to-end on a synthetic dataset: video + CVAT XML + calibration, run the generator, load with the kit."""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from dataset_generator.pipeline import run
from . import helpers as H

KIT = H.REPO / "reid_eval_kit"
VENV_PY = sys.executable  # the interpreter running the tests (works in any venv)


def _road_box(P, frac, w, h):
    x0, y0, x1, y1 = H.box_for_ground(P, frac, w, h)
    return x0, y0, x1, y1


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="dsgen_e2e_"))
        root = cls.tmp / "server"
        for d in ("videos", "annotations", "calibration"):
            (root / d).mkdir(parents=True)
        cls.root = root
        cls.out = cls.tmp / "out"
        frac = 0.75  # central road side, snippet convention
        W_, H_ = 60, 40
        tracks = []
        # 1: car receding (+y) at 5 m/s, 30 frames, plus one box beyond the video end (frame 40)
        pts1 = [(-2.0, 0.5 * f, 0.0) for f in range(30)]
        boxes1 = [(f, *_road_box(P, frac, W_, H_), 0, 0) for f, P in enumerate(pts1)]
        boxes1.append((40, *_road_box((-2.0, 20.0, 0.0), frac, W_, H_), 0, 0))
        tracks.append({"id": 1, "label": "car", "boxes": boxes1})
        # 2: car approaching (-y) at 5 m/s, 30 frames, occluded flag set on frame 3
        pts2 = [(2.0, 14.5 - 0.5 * f, 0.0) for f in range(30)]
        boxes2 = [(f, *_road_box(P, frac, W_, H_), 0, int(f == 3)) for f, P in enumerate(pts2)]
        tracks.append({"id": 2, "label": "car", "boxes": boxes2})
        # 3: van (maps to car), stationary, 5 frames
        tracks.append({"id": 3, "label": "van", "boxes": [(f, *_road_box((0.0, 10.0, 0.0), frac, W_, H_), 0, 0)
                                                          for f in range(5)]})
        # 4: motorcycle (wrong class), 5 frames
        tracks.append({"id": 4, "label": "motorcycle", "boxes": [(f, *_road_box((-3.0, 25.0, 0.0), frac, W_, H_), 0, 0)
                                                                 for f in range(5)]})
        # 5: car too small (20x20), 5 frames
        tracks.append({"id": 5, "label": "car", "boxes": [(f, *_road_box((-6.0, 8.0, 0.0), frac, 20, 20), 0, 0)
                                                         for f in range(5)]})
        # 6: car inside the ignore zone (zone_a_ignorer), 5 frames
        tracks.append({"id": 6, "label": "car", "boxes": [(f, *_road_box((6.0, 8.0, 0.0), frac, W_, H_), 0, 0)
                                                         for f in range(5)]})
        # 7: car cut by the left image edge, 5 frames
        tracks.append({"id": 7, "label": "car", "boxes": [(f, -5.0, 150.0, 55.0, 190.0, 0, 0) for f in range(5)]})
        # 8: car flagged outside=1, 5 frames
        tracks.append({"id": 8, "label": "car", "boxes": [(f, *_road_box((-4.0, 12.0, 0.0), frac, W_, H_), 1, 0)
                                                         for f in range(5)]})
        # 9: car far away (~75 m), 3 frames
        tracks.append({"id": 9, "label": "car", "boxes": [(f, *_road_box((0.0, 60.0, 0.0), frac, W_, H_), 0, 0)
                                                         for f in range(3)]})
        # ignore zone covering track 6's centre, frames 0..4
        cx = H.box_for_ground((6.0, 8.0, 0.0), frac, W_, H_)
        ignore = [{"id": 100, "label": "zone_a_ignorer",
                   "boxes": [(f, cx[0] - 30, cx[1] - 30, cx[2] + 30, cx[3] + 30, 0, 0) for f in range(5)]}]

        # video A: usable, mp4 upper-case extension, 30 frames at 10 fps
        H.write_video(root / "videos" / "sessA.MP4", 30, fps=10.0, seed=1)
        H.write_cvat(root / "annotations" / "sessA.xml", tracks, ignore)
        H.write_calibration(root / "calibration" / "sessA.xml", road_side="central")
        # video B: calibration width does not match the video -> calibration_mismatch
        H.write_video(root / "videos" / "sessB.mp4", 10, fps=10.0, seed=2)
        H.write_cvat(root / "annotations" / "sessB.xml", [], [])
        H.write_calibration(root / "calibration" / "sessB.xml", width=800)
        # video C: no calibration file -> missing_file
        H.write_video(root / "videos" / "sessC.mp4", 10, fps=10.0, seed=3)
        H.write_cvat(root / "annotations" / "sessC.xml", [], [])

        cls.cfg = H.base_config(root, cls.out, mode="full")
        cls.summary = run(cls.cfg, H.CONFIG)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def meta(self):
        with open(self.out / "videos" / "sessA" / "meta.json", encoding="utf-8") as f:
            return json.load(f)

    def test_videos_selection(self):
        s = self.summary["videos"]
        self.assertEqual(s["usable"], 2)      # sessA (.MP4) and sessB; sessC lacks calibration
        self.assertEqual(s["processed"], 1)   # sessB fails on calibration size
        self.assertEqual(s["failed"], 1)
        with open(self.out / "removed.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        reasons = {(r["video_id"], r["reason"]) for r in rows if r["track_id"] == ""}
        self.assertIn(("sessC", "missing_file"), reasons)
        self.assertIn(("sessB", "calibration_mismatch"), reasons)

    def test_meta_counts_and_reasons(self):
        m = self.meta()
        self.assertEqual(m["n_crops"], sum(len(t["crops"]) for t in m["tracks"]))
        kept_tracks = {t["track_id"]: len(t["crops"]) for t in m["tracks"]}
        self.assertEqual(kept_tracks[1], 30)     # receding car, frame 40 rejected
        self.assertEqual(kept_tracks[2], 30)     # approaching car
        self.assertEqual(kept_tracks[3], 5)      # van mapped to car
        for tid in (4, 5, 6, 7, 8, 9):
            self.assertNotIn(tid, kept_tracks, f"track {tid} should be fully rejected")
        reasons = {}
        for r in m["rejected_crops"]:
            reasons.setdefault(r["track_id"], set()).add(r["reason"])
        self.assertEqual(reasons[4], {"wrong_class"})
        self.assertEqual(reasons[5], {"too_small"})
        self.assertEqual(reasons[6], {"ignore_zone"})
        self.assertEqual(reasons[7], {"cut_by_edge"})
        self.assertEqual(reasons[8], {"not_visible"})
        self.assertEqual(reasons[9], {"outside_zone"})
        self.assertIn({"frame_not_in_video"}, [{r["reason"]} for r in m["rejected_crops"] if r["track_id"] == 1])

    def test_viewpoint_and_quality(self):
        m = self.meta()
        by = {t["track_id"]: t for t in m["tracks"]}
        self.assertTrue(all(c["view_bin"] == "rear" for c in by[1]["crops"][1:-1]))
        self.assertTrue(all(c["view_bin"] == "front" for c in by[2]["crops"][1:-1]))
        self.assertTrue(all(c["view_bin"] == "unknown" for c in by[3]["crops"]))  # stationary van
        for tid, d, x in ((1, 1, -2.0), (2, -1, 2.0)):  # camera at (0, -15): the angle of every frame, also at the two ends of the track
            for c in by[tid]["crops"]:
                y = 0.5 * c["frame"] if d == 1 else 14.5 - 0.5 * c["frame"]
                want = np.degrees(np.arctan2(-d * (0 - x), d * (-15 - y)))
                self.assertLess(abs((c["view_azimuth_deg"] - want + 180) % 360 - 180), 0.5, (tid, c["frame"]))
        self.assertGreater(np.ptp([abs(c["view_azimuth_deg"]) for c in by[2]["crops"]]), 3)  # it changes although the car drives straight
        self.assertEqual(m["crop_params"]["generator_version"], "0.2.0")
        c = by[1]["crops"][10]
        self.assertEqual(c["frame"], 10)
        self.assertTrue(c["position_reliable"])
        # frame 10 of track 1 is at road point (-2, 5, 0); camera at (0, -15, 6)
        self.assertAlmostEqual(c["distance_m"], float(np.sqrt(2.0 ** 2 + 20.0 ** 2 + 6.0 ** 2)), places=2)
        self.assertAlmostEqual(c["position_road_m"][0], -2.0, places=2)
        self.assertAlmostEqual(c["position_road_m"][1], 5.0, places=2)
        self.assertTrue(c["quality"]["sharpness_laplacian_var"] > 0)
        self.assertEqual(by[2]["crops"][3]["occluded_annot"], True)

    def test_crops_on_disk_are_224_square(self):
        m = self.meta()
        for t in m["tracks"]:
            for c in t["crops"]:
                img = cv2.imread(str(self.out / "videos" / "sessA" / c["crop_file"]))
                self.assertEqual(img.shape, (224, 224, 3))
                self.assertIn("pad_x", c["crop_transform"])

    def test_kit_loader_reads_output(self):
        cmd = [str(VENV_PY), "-c",
               f"from reid_data import load_dataset; r = load_dataset({str(self.out)!r}, verbose=False); "
               f"print(len(r))"]
        res = subprocess.run(cmd, cwd=str(KIT), capture_output=True, text=True, timeout=300)
        self.assertEqual(res.returncode, 0, res.stderr)
        n_loaded = int(res.stdout.strip().splitlines()[-1])
        self.assertEqual(n_loaded, self.meta()["n_crops"])


if __name__ == "__main__":
    unittest.main()
