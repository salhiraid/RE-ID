"""The metadata is read as our own tools write it: dataset_generator and track_dataset run on a small fake video, no hand-made meta.json."""
from __future__ import annotations

import contextlib
import io
import json
import logging
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from dataset_generator.pipeline import run as generate
from dataset_generator.tests import helpers as D
from internal_dataset import views as V
from internal_dataset.sources import load_kit, read_crop
from internal_dataset.tests.helpers import true_azimuth
from problem_extractor.inputs import load_config
from problem_extractor.track_dataset import run as make_track_set

W_, H_, FRAC, N = 60, 40, 0.75, 40
CARS = {1: (-3.0, 3.0, 1), 2: (3.0, 24.0, -1)}  # id: lane x, first y, direction


def place(car, f):
    x, y0, d = CARS[car]
    return (x, y0 + d * 0.5 * f, 0.0)


class RealFormatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logging.disable(logging.WARNING)
        cls.addClassCleanup(logging.disable, logging.NOTSET)
        td = tempfile.TemporaryDirectory()
        cls.addClassCleanup(td.cleanup)
        t = cls.td = Path(td.name)
        for d in ("videos", "annotations", "calibration", "tracking", "eval"):
            (t / d).mkdir()
        boxes = {c: [(f, *D.box_for_ground(place(c, f), FRAC, W_, H_), 0, int(f == 3)) for f in range(N)] for c in CARS}
        D.write_video(t / "videos" / "a.mp4", N, fps=10.0)
        D.write_cvat(t / "annotations" / "a.xml", [{"id": c, "label": "car", "boxes": b} for c, b in boxes.items()])
        D.write_calibration(t / "calibration" / "a.xml", road_side="central")
        lines = []
        for c, bs in boxes.items():  # a tracker that is right; its ids are 10 and 20
            for f, x0, y0, x1, y1, *_ in bs:
                kps = " ".join(f"{x0} {y0} 1.00" if k < 12 else "-1 -1.00 0.00" for k in range(31))
                lines.append(f"{f} {c * 10} {x0:.2f} {y0:.2f} {x1 - x0:.2f} {y1 - y0:.2f} 0.9 car -1 -1 {kps} 0 0 0 0")
        (t / "tracking" / "a.txt").write_text("\n".join(lines) + "\n")

    def check(self, crops):
        self.assertGreater(len(crops), 60)
        self.assertEqual({c.vehicle for c in crops}, {"a:1", "a:2"})
        cam = V.set_azimuths(crops)["a"]
        np.testing.assert_allclose(cam, D.camera("central").extrinsics.translation, atol=0.3)
        for c in crops:
            car = int(c.vehicle.split(":")[1])
            want = true_azimuth(cam[:2], place(car, c.frame)[:2], (0, CARS[car][2]))
            self.assertLess(abs((c.azimuth - want + 180) % 360 - 180), 3, c.uid)
        im = read_crop(crops[0])
        self.assertAlmostEqual(im.shape[1] / im.shape[0], crops[0].size[0] / crops[0].size[1], delta=0.1)  # the padding is gone
        self.assertTrue(all(c.box is not None and c.time_s is not None for c in crops))

    def test_dataset_generator(self):
        cfg = D.base_config(self.td, self.td / "out")
        with contextlib.redirect_stdout(io.StringIO()):
            generate(cfg, "cfg.yaml")
        crops = load_kit(self.td / "out")
        self.check(crops)
        self.assertTrue(any(c.occluded for c in crops))
        meta = json.loads((self.td / "out" / "videos" / "a" / "meta.json").read_text())
        stored = {f"a/{c['crop_file']}": c["view_azimuth_deg"] for t in meta["tracks"] for c in t["crops"]}
        for c in crops:  # the generator and the builder agree on angle and sign
            self.assertLess(abs((c.azimuth - stored[c.uid] + 180) % 360 - 180), 3, c.uid)

    def test_track_set(self):
        cfg = {"eval_all": str(self.td / "eval"), "tracking_dir": str(self.td / "tracking"), "videos_dir": str(self.td / "videos"),
               "annotation_dir": str(self.td / "annotations"), "calibration_dir": str(self.td / "calibration"), "out_dir": str(self.td / "ts"),
               "frame_base": 0, "crop_size": 224, "min_box_px": 32, "video_ids": None, "overwrite": False}
        (self.td / "cfg.yaml").write_text(yaml.safe_dump(cfg))
        with contextlib.redirect_stdout(io.StringIO()):
            make_track_set(load_config(self.td / "cfg.yaml"))
        crops = load_kit(self.td / "ts" / "track_set")
        self.check(crops)
        self.assertEqual({c.track for c in crops}, {"10", "20"})
        self.assertEqual(int(crops[0].visible.sum()), 12)


if __name__ == "__main__":
    unittest.main()
