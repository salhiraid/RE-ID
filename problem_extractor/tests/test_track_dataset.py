"""Track dataset: keypoints, labels, occlusion, positions (with and without calibration), every box a crop or a rejection."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from dataset_generator.calib import Plane, load_calibration
from dataset_generator.geometry import ground_point_px

from problem_extractor.inputs import load_config
from problem_extractor.parsers import parse_tracking
from problem_extractor.track_dataset import expected_frame_size, run

from . import helpers as H

CAL_DIR = H.REPO / "example" / "calibration"
W, HGT, NF = 1920, 1080, 10  # the real 787 frame size (annotation original_size, calibration live window)
# hypo 1: below the horizon (verge snippet ground point x+w/4, y+h projects); 2 also; 3 too small; 4 cut by the right edge;
# 5 starts after the video; 6 above the horizon (ray misses the road plane)
BOX = {1: (900, 800, 200, 100), 2: (1000, 900, 100, 80), 3: (10, 10, 20, 20), 4: (1900, 500, 50, 50),
       5: (600, 600, 100, 100), 6: (900, 100, 200, 50)}
FRAMES = {1: range(0, NF), 2: range(0, 5), 3: range(0, 1), 4: range(0, 1), 5: range(11, 12), 6: range(0, 3)}
# fixed values of the road position of hypo 1 (verge, snippet ground point, 1920x1080 live calibration), checked by a
# forward projection back to the ground pixel and by the camera-centre distance
HYPO1_ROAD_M = (-18.89574467, -0.26742363)
HYPO1_DISTANCE_M = 9.70720872734371
ANN = {"7": (1, range(0, NF)), "8": (2, range(0, 3))}  # annotation track -> (hypo box it covers, frames)


def tracking_line(f: int, hid: int, box) -> str:
    x, y, w, h = box
    kps = [f"{x} {y} 1.00" if k < 15 else "-1 -1.00 0.00" for k in range(31)]  # 15 visible keypoints
    return (f"{f} {hid} {x} {y} {w} {h} 0.9 car -340282346638528859811704183484516925440.000 -1 "
            + " ".join(kps) + " 1.5 -2.0 0.1 0.2")


def annotation_xml() -> str:
    tracks = []
    for aid, (hid, frames) in ANN.items():
        x, y, w, h = BOX[hid]
        boxes = "".join(f'<box frame="{f}" keyframe="1" outside="0" occluded="{int(f == 3)}" xtl="{x}" ytl="{y}" '
                        f'xbr="{x + w}" ybr="{y + h}" z_order="0"></box>' for f in frames)
        tracks.append(f'<track id="{aid}" label="car" source="manual">{boxes}</track>')
    return "<annotations><version>1.1</version>" + "".join(tracks) + "</annotations>\n"


def write_video(path: Path, size=(W, HGT)) -> None:
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    assert vw.isOpened(), "cv2 cannot write mp4v"
    for i in range(NF):
        vw.write(np.full((h, w, 3), (4 * i) % 256, dtype=np.uint8))
    vw.release()


class FrameSizeGuardTest(unittest.TestCase):
    """Tracking coordinates must be in the size the calibration expects (live window if present, else image size)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="probex_guard_"))
        cls.tracking = cls.tmp / "tracking"
        cls.tracking.mkdir()
        (cls.tracking / "787.txt").write_text(TrackDatasetTest.tracking_text(), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_with(self, name, video_size, cal_dir):
        vids = self.tmp / name / "videos"
        vids.mkdir(parents=True)
        write_video(vids / "787.mp4", video_size)
        out = self.tmp / name / "out"
        cfg = {"eval_all": str(self.tmp), "tracking_dir": str(self.tracking), "videos_dir": str(vids),
               "calibration_dir": str(cal_dir), "out_dir": str(out), "frame_base": 0, "crop_size": 224,
               "min_box_px": 32, "video_ids": ["787"], "overwrite": False}
        (self.tmp / name).mkdir(exist_ok=True)
        (self.tmp / name / "cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return run(load_config(self.tmp / name / "cfg.yaml")), out / "track_set"

    def test_matching_size_passes(self):
        self.assertEqual(expected_frame_size(CAL_DIR / "787.xml"), (1920, 1080, "live window"))
        s, root = self.run_with("match", (1920, 1080), CAL_DIR)
        self.assertEqual(s["errors"], {})
        self.assertTrue((root / "videos" / "787" / "meta.json").is_file())

    def test_2048x1536_video_against_787_calibration_fails_and_names_both_sizes(self):
        s, root = self.run_with("wrong", (2048, 1536), CAL_DIR)
        msg = s["errors"]["787"]
        self.assertIn("2048x1536", msg)
        self.assertIn("1920x1080", msg)
        self.assertIn("live window", msg)
        self.assertNotIn("787", s["videos"])
        self.assertFalse((root / "videos" / "787" / "meta.json").exists())

    def test_calibration_without_subwindow_parameters_uses_the_image_size(self):
        cal = self.tmp / "cal_no_sw"
        cal.mkdir()
        lines = [ln for ln in (CAL_DIR / "787.xml").read_text(encoding="utf-8").splitlines()
                 if "sw/camera/live/resizing" not in ln]
        (cal / "787.xml").write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.assertEqual(expected_frame_size(cal / "787.xml"), (2048, 1536, "calibrated image"))
        s, _ = self.run_with("no_sw_ok", (2048, 1536), cal)
        self.assertEqual(s["errors"], {})
        s, _ = self.run_with("no_sw_bad", (1920, 1080), cal)
        self.assertIn("calibrated image", s["errors"]["787"])


class TrackDatasetTest(unittest.TestCase):
    """Two videos: 787 (calibration in example/calibration) and 101 (no calibration file)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="probex_track_"))
        t = cls.tmp
        (t / "tracking").mkdir()
        (t / "videos").mkdir()
        (t / "annotation").mkdir()
        for vid in ("787", "101"):
            (t / "tracking" / f"{vid}.txt").write_text(cls.tracking_text(), encoding="utf-8")
            write_video(t / "videos" / f"{vid}.mp4")
            (t / "annotation" / f"{vid}.xml").write_text(annotation_xml(), encoding="utf-8")
        (t / "eval").mkdir()
        cfg = {"eval_all": str(t / "eval"), "tracking_dir": str(t / "tracking"), "videos_dir": str(t / "videos"),
               "annotation_dir": str(t / "annotation"), "calibration_dir": str(CAL_DIR),
               "out_dir": str(t / "out"), "frame_base": 0, "crop_size": 224, "min_box_px": 32,
               "video_ids": None, "overwrite": False}
        (t / "cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        run(load_config(t / "cfg.yaml"))
        cls.root = t / "out" / "track_set"
        cls.meta = {v: json.loads((cls.root / "videos" / v / "meta.json").read_text()) for v in ("787", "101")}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @staticmethod
    def tracking_text() -> str:
        lines = ["# frame id x y w h score category quality assoc [31 x: visibility x y] vx vy svx svy"]
        for hid, frames in FRAMES.items():
            lines += [tracking_line(f, hid, BOX[hid]) for f in frames]
        return "\n".join(lines) + "\n"

    def track(self, vid, hid):
        return next(t for t in self.meta[vid]["tracks"] if t["track_id"] == str(hid))

    def test_every_box_is_a_crop_or_a_rejection(self):
        for vid in ("787", "101"):
            tracking, _ = parse_tracking((self.tmp / "tracking" / f"{vid}.txt").read_text(), 0)
            total = sum(len(v) for v in tracking.values())
            m = self.meta[vid]
            self.assertEqual(m["n_crops"] + len(m["rejected_crops"]), total)
            reasons = sorted((r["track_id"], r["frame"], r["reason"]) for r in m["rejected_crops"])
            self.assertEqual(reasons, [("3", 0, "too_small"), ("4", 0, "cut_by_edge"), ("5", 11, "frame_not_in_video")])
            for t in m["tracks"]:
                for c in t["crops"]:
                    img = cv2.imread(str(self.root / "videos" / vid / c["crop_file"]))
                    self.assertEqual(img.shape, (224, 224, 3))

    def test_keypoints_are_31_booleans_and_the_visible_indices(self):
        c = self.track("787", 1)["crops"][0]
        self.assertEqual(len(c["keypoints"]["visible"]), 31)
        self.assertEqual(c["keypoints"]["visible_indices"], list(range(15)))  # the fixture marks keypoints 0-14 visible
        self.assertEqual(c["keypoints"]["visible"], [k < 15 for k in range(31)])
        self.assertEqual(c["keypoints"]["n_visible"], 15)

    def test_labels_crop_level_and_track_identity(self):
        t1 = self.track("787", 1)
        self.assertEqual((t1["identity_id"], t1["label_source"]), ("7", "annotation_iou"))
        t2 = self.track("787", 2)
        self.assertEqual([(c["frame"], c["identity_id"], c["label_source"]) for c in t2["crops"]],
                         [(0, "8", "annotation_iou"), (1, "8", "annotation_iou"), (2, "8", "annotation_iou"),
                          (3, None, "unlabelled"), (4, None, "unlabelled")])
        self.assertEqual(t2["identity_id"], "8")  # most frequent crop label

    def test_occlusion_from_the_matched_annotation_box(self):
        by_frame = {c["frame"]: c for c in self.track("787", 1)["crops"]}
        self.assertIs(by_frame[3]["occluded_annot"], True)
        self.assertIs(by_frame[0]["occluded_annot"], False)
        self.assertNotIn("occluded_annot", {c["frame"]: c for c in self.track("787", 2)["crops"]}[3])

    def test_position_below_the_horizon_has_the_fixed_road_point_and_distance(self):
        cal = load_calibration(CAL_DIR / "787.xml", video_size=(W, HGT))
        self.assertTrue(cal.subwindow)  # 1920x1080 is the live window of the 787 calibration
        crops = self.track("787", 1)["crops"]
        self.assertEqual(len(crops), 10)
        for c in crops:
            self.assertTrue(c["position_reliable"])
            self.assertAlmostEqual(c["position_road_m"][0], HYPO1_ROAD_M[0], places=4)
            self.assertAlmostEqual(c["position_road_m"][1], HYPO1_ROAD_M[1], places=4)
            self.assertAlmostEqual(c["distance_m"], HYPO1_DISTANCE_M, places=3)
            # independent check: the point projects back onto the ground pixel (x + w/4, y + h)
            X = np.array([c["position_road_m"][0], c["position_road_m"][1], 0.0])
            u, v = cal.camera.project_float(X)
            self.assertAlmostEqual(u, BOX[1][0] + BOX[1][2] / 4, delta=0.01)
            self.assertAlmostEqual(v, BOX[1][1] + BOX[1][3], delta=0.01)
        self.assertEqual(self.meta["787"]["crop_params"]["position_convention"],
                         {"ground_convention": "snippet", "road_side": "verge", "fraction_used": 0.25})

    def test_position_above_the_horizon_is_not_reliable_and_has_no_distance(self):
        crops = self.track("787", 6)["crops"]
        self.assertEqual(len(crops), 3)
        for c in crops:
            self.assertIs(c["position_reliable"], False)
            self.assertNotIn("position_road_m", c)
            self.assertNotIn("distance_m", c)

    def test_positions_absent_without_calibration(self):
        self.assertFalse(self.meta["101"]["calibration"]["available"])
        for t in self.meta["101"]["tracks"]:
            for c in t["crops"]:
                self.assertFalse({"position_road_m", "distance_m", "position_reliable"} & set(c))

    def test_kit_loader_reads_the_track_set(self):
        import sys
        kit = H.REPO / "reid_eval_kit"
        if str(kit) not in sys.path:
            sys.path.insert(0, str(kit))
        from reid_data import load_dataset
        recs = load_dataset(self.root, verbose=False)
        self.assertEqual(len(recs), self.meta["787"]["n_crops"] + self.meta["101"]["n_crops"])
        pos = [r for r in recs if r.video_id == "787" and r.position_xy is not None]
        self.assertEqual(len(pos), 15)  # hypo 1 (10 crops) and hypo 2 (5 crops) project; hypo 6 (above horizon) does not
        self.assertEqual(sum(r.position_xy is not None for r in recs if r.video_id == "101"), 0)
        self.assertEqual({r.identity_id for r in recs if r.video_id == "787" and r.tracklet_id == "787_1"}, {"7"})


if __name__ == "__main__":
    unittest.main()
