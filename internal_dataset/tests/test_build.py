"""The whole tool on the synthetic scene of helpers.py, where the right answers are known."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import logging
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from dataset_generator.tests.helpers import camera
from internal_dataset import __main__ as cli
from internal_dataset import build as B
from internal_dataset import views as V
from internal_dataset.read import read_dataset
from internal_dataset.sources import load_folder, load_kit, read_crop
from internal_dataset.tests import helpers as H

ENCODER = "internal_dataset.tests.helpers:toy_encode"


def rows(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def edit(path, changes: dict) -> None:
    """changes: {pid: {column: value}} in vehicles.csv."""
    rs = rows(path)
    for r in rs:
        r.update({k: str(v) for k, v in changes.get(int(r["pid"]), {}).items()})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rs[0]))
        w.writeheader()
        w.writerows(rs)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logging.disable(logging.WARNING)
        cls.addClassCleanup(logging.disable, logging.NOTSET)
        td = tempfile.TemporaryDirectory()
        cls.addClassCleanup(td.cleanup)
        cls.td = Path(td.name)

    @classmethod
    def config(cls, name, root, *sets) -> dict:
        path = cls.td / f"{name}.yaml"
        path.write_text(f"source: {{root: {root}}}\nout_dir: {cls.td / name}\nencoder: {ENCODER}\n", encoding="utf-8")
        return cli.load_config(path, sets)


class AnnotatedBuildTests(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.truth = H.make_scene(cls.td / "scene", videos=5, per_video=8)
        cls.summary = B.build(cls.config("labelled", cls.td / "scene", "groups.lookalike_cos=0.97", "views.per_vehicle=5"))
        cls.out = cls.td / "labelled"
        cls.vehicles, cls.crops = rows(cls.out / "vehicles.csv"), rows(cls.out / "crops.csv")

    def test_camera_and_angles_come_from_positions_alone(self):
        crops = load_kit(self.td / "scene")
        cam = V.set_azimuths(crops)["vid0"]
        np.testing.assert_allclose(cam, np.asarray(camera("central").extrinsics.translation, float), atol=0.05)
        for c in crops:
            err = (c.azimuth - self.truth[c.vehicle]["azimuth"][c.frame] + 180) % 360 - 180
            self.assertLess(abs(err), 0.5, c.uid)

    def test_labels_are_the_annotation(self):
        by_pid = {r["pid"]: r for r in self.vehicles}
        self.assertEqual(len(by_pid), len({r["vehicle"] for r in self.vehicles}))
        for c in self.crops:
            video, vehicle = c["uid"].split("/")[0], c["uid"].split("/")[2]
            self.assertEqual(by_pid[c["pid"]]["vehicle"], f"{video}:{vehicle}")
        self.assertEqual({r["label_source"] for r in self.vehicles}, {"annotation"})

    def test_colours(self):
        self.assertEqual([r["colour"] for r in self.vehicles], [self.truth[r["vehicle"]]["paint"] for r in self.vehicles])

    def test_few_and_different_views(self):
        by_pid = defaultdict(list)
        for c in self.crops:
            by_pid[c["pid"]].append(c)
        for cs in by_pid.values():
            self.assertTrue(4 <= len(cs) <= 5)
            frames = sorted(int(c["frame"]) for c in cs)
            self.assertGreaterEqual(min(np.diff(frames)), 2)  # 28 frames in, no neighbours out
        self.assertGreater(self.summary["median_azimuth_span"], 25)

    def test_lookalikes_share_a_group_and_sit_together(self):
        partner = lambda v: f"{v.split(':')[0]}:{(int(v.split(':')[1]) - 1 ^ 1) + 1}"  # noqa: E731  vehicles 1-2, 3-4, ... are drawn alike
        gid = {r["vehicle"]: r["gid"] for r in self.vehicles}
        same = [gid[v] == gid[partner(v)] for v in gid if partner(v) in gid]
        self.assertGreater(np.mean(same), 0.7)
        paints = defaultdict(set)
        for v, g in gid.items():
            paints[g].add(self.truth[v]["paint"])
        self.assertTrue(all(len(p) == 1 for p in paints.values()))  # never two colours in one group

    def test_split_by_video(self):
        side = defaultdict(set)
        for r in self.vehicles:
            side[r["split"]].add(r["video"])
        self.assertEqual(set(side), {"train", "val"})
        self.assertFalse(side["train"] & side["val"])

    def test_images_have_no_padding_and_sheets_exist(self):
        for c in self.crops[::9]:
            im = cv2.imread(str(self.out / c["file"]))
            self.assertLess(abs(im.shape[1] / im.shape[0] - float(c["box_w"]) / float(c["box_h"])), 0.12)
        self.assertEqual(len(list((self.out / "sheets").glob("*.jpg"))), self.summary["sheets"])
        self.assertTrue((self.out / "sheets" / "index.md").is_file())

    def test_hand_corrections(self):
        out = self.td / "labelled"
        original = (out / "vehicles.csv").read_text()
        train = [int(r["pid"]) for r in self.vehicles if r["split"] == "train"]
        val = [int(r["pid"]) for r in self.vehicles if r["split"] == "val"]
        a, b, c, d = train[:4]
        n = len(read_dataset(out, "train"))
        size = {p: sum(int(r["pid"]) == p for r in self.crops) for p in train}
        try:
            edit(out / "vehicles.csv", {a: {"keep": 0}, b: {"merge_into": c}, c: {"merge_into": d}})
            got = read_dataset(out, "train")
            pids = [r["pid"] for r in got]
            self.assertEqual(len(got), n - size[a])
            self.assertFalse({a, b, c} & set(pids))
            self.assertEqual(pids.count(d), size[b] + size[c] + size[d])
            for bad, text in (({a: {"merge_into": b}, b: {"merge_into": a}}, "bad merge_into"), ({a: {"merge_into": 99999}}, "bad merge_into"),
                              ({a: {"merge_into": val[0]}}, "different splits")):
                (out / "vehicles.csv").write_text(original)
                edit(out / "vehicles.csv", bad)
                with self.assertRaisesRegex(ValueError, text):
                    read_dataset(out, "train")
        finally:
            (out / "vehicles.csv").write_text(original)

    def test_evaluation_videos_never_enter(self):
        split = self.td / "eval_split_v1.json"
        split.write_text(json.dumps({"validation": ["vid0"], "test": ["vid1", "vid2"]}))
        B.build(self.config("no_eval", self.td / "scene", f"exclude_splits=[{split}]", "sheets=false"))
        self.assertEqual({r["video"] for r in rows(self.td / "no_eval" / "crops.csv")}, {"vid3", "vid4"})
        split.write_text(json.dumps({"validation": ["vid0", "vid3"], "test": ["vid1", "vid2", "vid4"]}))
        with self.assertRaisesRegex(SystemExit, "holdout-videos"):
            B.build(self.config("all_eval", self.td / "scene", f"exclude_splits=[{split}]"))

    def test_refusals(self):
        with self.assertRaisesRegex(SystemExit, "not empty"):
            B.build(self.config("labelled", self.td / "scene"))
        with self.assertRaisesRegex(SystemExit, "calibrat"):
            B.build(self.config("nocal", self.td / "scene", "labels=images"))
        with self.assertRaises(SystemExit):
            B.build(self.config("ingit", self.td / "scene", f"out_dir={Path(__file__).parent / 'data'}"))
        with self.assertRaisesRegex(SystemExit, "unknown config key 'views.foo'"):
            self.config("bad", self.td / "scene", "views.foo=1")

    def test_size_limits(self):
        s = B.build(self.config("small", self.td / "scene", "select.max_vehicles=10", "select.max_per_video=3", "sheets=false"))
        self.assertLessEqual(s["vehicles"], 10)
        per = defaultdict(int)
        for r in rows(self.td / "small" / "vehicles.csv"):
            per[r["video"]] += 1
        self.assertLessEqual(max(per.values()), 3)


class ImagesOnlyTests(Base):
    """No annotation: tracks whose ids were swapped between look-alikes, then loose images."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        H.make_scene(cls.td / "annotated", videos=12, per_video=10)
        H.make_scene(cls.td / "tracks", videos=4, per_video=10, seed=9, tracker=True)
        cls.cal = cls.td / "cal.npz"
        cls.report = B.calibrate(cls.config("cal", cls.td / "annotated"), cls.cal)

    def test_calibration_report(self):
        self.assertLess(self.report["view_median_error_deg"], 30)
        self.assertGreaterEqual(max(r["precision"] for r in self.report["tracks_curve"] if r["pairs"] >= 50), 0.95)

    def test_swapped_tracks_do_not_mix_vehicles(self):
        s = B.build(self.config("pseudo", self.td / "tracks", "labels=images", f"calibration={self.cal}"))
        self.assertGreaterEqual(s["checked_against_annotation"]["precision"], 0.95)
        self.assertGreaterEqual(s["checked_against_annotation"]["recall"], 0.6)
        self.assertGreaterEqual(s["vehicles"], 30)
        truth = {c.uid: c.vehicle for c in load_kit(self.td / "tracks")}
        real = defaultdict(set)
        for c in rows(self.td / "pseudo" / "crops.csv"):
            real[c["pid"]].add(truth[c["uid"]])
        self.assertGreaterEqual(np.mean([len(v) == 1 for v in real.values()]), 0.95)

    def test_loose_images(self):
        """Files named <video>_<frame>_<n>.jpg, no tracks: the images of one vehicle find each other. The angle is estimated."""
        folder, truth, rng = self.td / "loose", {}, np.random.default_rng(3)
        folder.mkdir()
        for i, c in enumerate(load_kit(self.td / "tracks")):
            if rng.random() < 0.6:
                name = f"{c.video}_{c.frame:05d}_{i}.jpg"
                cv2.imwrite(str(folder / name), read_crop(c), [cv2.IMWRITE_JPEG_QUALITY, 95])
                truth[name] = c.vehicle
        s = B.build(self.config("loose_out", folder, "source.type=folder", r"source.pattern='(?P<video>vid\d+)_(?P<frame>\d+)_'", "source.fps=10",
                                "labels=images", f"calibration={self.cal}"))
        real, crops = defaultdict(list), rows(self.td / "loose_out" / "crops.csv")
        for c in crops:
            real[c["pid"]].append(truth[c["uid"]])
        pure = [max(v.count(x) for x in set(v)) / len(v) for v in real.values()]
        self.assertGreater(np.mean(pure), 0.9)
        self.assertGreater(len(real), 10)
        self.assertGreater(np.mean([c["azimuth"] != "" for c in crops]), 0.5)
        self.assertGreater(s["dropped_maybe_same_as_another"] + s["vehicles"], 0)

    def test_folder_pattern_must_match(self):
        folder = self.td / "odd"
        folder.mkdir()
        cv2.imwrite(str(folder / "x.jpg"), np.zeros((20, 20, 3), np.uint8))
        self.assertIsNone(load_folder(folder)[0].track)
        with self.assertRaisesRegex(SystemExit, "do not match"):
            load_folder(folder, r"(?P<video>\d+)_")


class ProbeTests(Base):
    def test_colour_and_type_probe_from_veri_labels(self):
        root, rng, items = self.td / "veri", np.random.default_rng(0), []
        (root / "image_train").mkdir(parents=True)
        ids = {"white": 7, "black": 10, "red": 5, "blue": 6, "silver_gray": 4}  # VeRi colorID
        for v in range(40):
            paint = list(ids)[v % 5]
            mark = rng.integers(0, 256, (2, 3))
            for k in range(6):
                name = f"{v + 1:04d}_c001_{k:08d}_0.jpg"
                cv2.imwrite(str(root / "image_train" / name), H.draw(paint, 60 * k, mark, 120, 80, rng))
                items.append(f'<Item imageName="{name}" vehicleID="{v + 1:04d}" cameraID="c001" colorID="{ids[paint]}" typeID="{1 + v % 5}" />')
        (root / "train_label.xml").write_bytes(('<?xml version="1.0" encoding="gb2312"?>\n<TrainingImages Version="1.0"><Items number="1">'
                                                + "\n".join(items) + "</Items></TrainingImages>").encode("gb2312"))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main(["probe", "--veri", str(root), "--out", str(self.td / "probe.npz"), "--encoder", ENCODER])
        r = json.loads(buf.getvalue())
        self.assertGreater(r["colour_accuracy"], 0.9)
        self.assertGreater(r["pixel_rule_colour_accuracy"], 0.9)
        self.assertGreater(r["type_accuracy"], 0.9)  # here the type is a function of the paint
        H.make_scene(self.td / "s", videos=3, per_video=6)
        B.build(self.config("probed", self.td / "s", f"probe={self.td / 'probe.npz'}", "sheets=false"))
        self.assertTrue(all(v["type"] for v in rows(self.td / "probed" / "vehicles.csv")))


if __name__ == "__main__":
    unittest.main()
