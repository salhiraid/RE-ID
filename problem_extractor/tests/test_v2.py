"""v2 rules (docs/PROBLEM_REID_V2.md): multi-record swaps, 107-column tracking, lost/gap, history window, candidates,
keypoint metadata, Kalman box. Synthetic data from helpers.py; the real example is checked when it is present."""
import json
import tempfile
import unittest
from pathlib import Path

import yaml

from problem_extractor.inputs import load_config
from problem_extractor.crops import (export_video_crops, gap_before, kalman_box, keypoint_meta, lost_frames,
                                     plan_requests)
from problem_extractor.parsers import Pred, parse_associations, parse_swaps, parse_tracking
from problem_extractor.problems import build_problems, number_problems

from . import helpers as H

REPO_SWAPS = Path(__file__).resolve().parents[2] / "example" / "eval_all" / "787_vehicle.swaps.txt"


def tracking_text_107(skip=frozenset()) -> str:
    """Real 107-column layout for helpers.BOXES: 15 keypoints visible per line, velocity 1.5 -2.0 0.1 0.2.
    skip: (track id, frame) pairs with no line."""
    lines = []
    for hid, (x, y, w, h) in H.BOXES.items():
        for f in range(H.NF):
            if (hid, f) in skip:
                continue
            kps = [f"{x} {y} 1.00" if k < 15 else "-1 -1.00 0.00" for k in range(31)]
            lines.append(f"{f} {hid} {x} {y} {w} {h} 0.9 car -340282346638528859811704183484516925440.000 -1 "
                         + " ".join(kps) + " 1.5 -2.0 0.1 0.2")
    return "\n".join(lines) + "\n"


class SwapParseTest(unittest.TestCase):
    def test_every_record_on_a_line_is_read(self):
        text = ('"a.mp4" 10 7 vehicle 1 2 3 4 0 0.5 "a.mp4" 20 8 vehicle 1 2 3 4 0 0.5\n'
                '"a.mp4" 30 9 vehicle 1 2 3 4 0 0.5\n')
        self.assertEqual(parse_swaps(text), [(10, 7), (20, 8), (30, 9)])

    def test_example_file_has_18_records(self):
        self.assertTrue(REPO_SWAPS.is_file(), f"missing {REPO_SWAPS}")
        self.assertEqual(len(parse_swaps(REPO_SWAPS.read_text(encoding="utf-8"))), 18)   # entries: two per event (last old, first new)


class Tracking107Test(unittest.TestCase):
    def test_keypoints_and_velocity_from_107_columns(self):
        boxes, bad = parse_tracking(tracking_text_107())
        self.assertEqual(bad, 0)
        p = boxes[7][0]
        self.assertEqual(sum(p.visible), 15)
        self.assertEqual(len(p.visible), 31)
        self.assertEqual(p.vel, (1.5, -2.0, 0.1, 0.2))
        self.assertEqual((p.x, p.y, p.w, p.h, p.category), (100.0, 100.0, 50.0, 60.0, "car"))

    def test_short_line_parses_box_and_marks_keypoints_unknown(self):
        boxes, bad = parse_tracking(H.prediction_line(0, 7, (100, 100, 50, 60)) + "\n0 8 1 2 3 4 0.9 car\n")
        self.assertEqual(bad, 2)                   # both lines are not 107 columns: boxes kept, counted bad
        for tid in (7, 8):
            p = boxes[tid][0]
            self.assertIsNone(p.visible)
            self.assertIsNone(p.vel)
        self.assertEqual(boxes[8][0].category, "car")

    def test_other_lengths_keep_box_without_keypoints_and_count_bad(self):
        line = tracking_text_107().splitlines()[0].split()
        for cols in (line[:-1], line + ["0"]):   # 106 and 108 columns
            boxes, bad = parse_tracking(" ".join(cols) + "\n")
            p = boxes[7][0]
            self.assertEqual((p.visible, p.vel, bad), (None, None, 1))
            self.assertEqual((p.x, p.w), (100.0, 50.0))

    def test_line_under_8_columns_is_bad(self):
        boxes, bad = parse_tracking("0 7 1 2 3 4 0.9\n")
        self.assertEqual((boxes, bad), ({}, 1))


class LostAndWindowTest(unittest.TestCase):
    def test_gap_and_lost_frames(self):
        frames = [0, 1, 2, 7, 8, 9, 10, 11]
        self.assertEqual(gap_before(frames, 7), 4)     # frames 3..6 missing
        self.assertEqual(gap_before(frames, 8), 0)
        self.assertEqual(gap_before(frames, 0), 0)     # first box
        self.assertEqual(lost_frames(frames, 0, 20), [3, 4, 5, 6])
        self.assertEqual(lost_frames(frames, 5, 8), [5, 6])

    def test_history_window_bounds_and_candidate_only_at_event(self):
        track = {f: Pred(0, 0, 50, 50, 0.9, "car") for f in range(0, 300)}
        other = {f: Pred(0, 0, 50, 50, 0.9, "car") for f in (99, 100, 101)}
        tracking = {7: track, 9: other}
        problems = [{"problem_id": "p_swap_1", "type": "swap", "frame": 100, "hypo_ids": [7], "gt_ids": []}]
        reqs = plan_requests(problems, tracking, 60, candidates=True)
        hist = sorted(f for (pid, h, f), r in reqs.items() if h == 7)
        self.assertEqual((hist[0], hist[-1], len(hist)), (40, 160, 121))
        self.assertEqual([k for k, r in reqs.items() if r["kind"] == "candidate"], [("p_swap_1", 9, 100)])
        self.assertEqual(reqs[("p_swap_1", 7, 100)]["role"], "event")
        self.assertEqual(reqs[("p_swap_1", 7, 101)]["role"], "window")
        self.assertEqual(len(plan_requests(problems, tracking, 60, candidates=False)), 121)

    def test_kalman_box_uses_box_history_velocity_before_the_gap(self):
        def pred(x, y):
            return Pred(x, y, 50, 60, 0.9, "car")
        # moving 2 px right and 1 px up per frame, frames 10..14; T=16 is after the last box
        track = {f: pred(100 + 2 * f, 100 - f) for f in range(10, 15)}
        self.assertEqual(kalman_box(track, sorted(track), 16), [132.0, 84.0, 50, 60])
        # gap 13..19: the run before the gap is 10..12 (static), the box after the gap is ignored
        track = {10: pred(0, 0), 11: pred(0, 0), 12: pred(0, 0), 20: pred(100, 0), 21: pred(102, 0)}
        self.assertEqual(kalman_box(track, sorted(track), 22), [104.0, 0.0, 50, 60])   # run 20..21, v = 2 px/frame
        self.assertEqual(kalman_box({10: pred(0, 0), 11: pred(0, 0)}, [10, 11], 12), [0.0, 0.0, 50, 60])
        self.assertIsNone(kalman_box(track, sorted(track), 9))                          # no box before T
        self.assertIsNone(kalman_box({12: pred(0, 0), 20: pred(1, 1)}, [12, 20], 21))   # only one box before T
        self.assertIsNone(kalman_box({10: pred(0, 0)}, [10], 11))                       # fewer than 2 boxes


class KeypointMetaTest(unittest.TestCase):
    def test_visible_flags_and_indices(self):
        vis = tuple(k in (0, 2, 30) for k in range(31))
        meta = keypoint_meta(Pred(0, 0, 1, 1, 0.9, "car", vis, None))
        self.assertEqual((meta["n_total"], meta["n_visible"], meta["visible_indices"]), (31, 3, [0, 2, 30]))
        self.assertEqual(len(meta["visible"]), 31)
        self.assertIs(meta["visible"][2], True)
        self.assertIsNone(keypoint_meta(Pred(0, 0, 1, 1, 0.9, "car")))


class ExportV2Test(unittest.TestCase):
    """Export on a synthetic video with the 107-column tracking: candidates, lost crop, keypoints, dropped track."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.video = root / f"{H.VID}.mp4"
        H.write_video(cls.video)
        cls.out = root / "out"
        tracking, _ = parse_tracking(tracking_text_107(skip={(7, 10)}))   # track 7 has a gap at the swap frame
        h2g = parse_associations(H.ASSOC)[0]
        records, _ = build_problems(H.VID, H.ASSOC, H.SWITCHES, H.SWAPS, H.TRACK, tracking)
        problems = number_problems(H.VID, records)
        cls.meta = export_video_crops(H.VID, cls.video, cls.out, problems, tracking, window=2, crop_size=224,
                                      min_box_px=32, source={}, candidates=True, min_track_crops=2, assoc=h2g)
        cls.tracks = {t["track_id"]: t for t in cls.meta["tracks"]}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_candidates_are_one_crop_each_and_never_history(self):
        cands = [t for t in self.meta["tracks"] if t["problem_id"] == f"{H.VID}_swap_1" and t["kind"] == "candidate"]
        # 9 is cut by the image edge and 10 is too small: both rejected, so no candidate crop for them
        self.assertEqual(sorted(t["hypo_id"] for t in cands), [8, 11, 12, 13])
        for t in cands:
            self.assertEqual([c["role"] for c in t["crops"]], ["candidate"])
            self.assertEqual(t["crops"][0]["frame"], 10)
        self.assertNotIn(f"{H.VID}_swap_1_c7", self.tracks)   # the history hypo is not its own candidate

    def test_history_window_and_lost_crop_on_gap(self):
        tr = self.tracks[f"{H.VID}_swap_1_7"]
        self.assertEqual(tr["kind"], "history")
        self.assertEqual([c["frame"] for c in tr["crops"]], [8, 9, 11, 12])   # frame 10 has no box
        self.assertEqual(tr["lost_frames"], [10])
        after_gap = next(c for c in tr["crops"] if c["frame"] == 11)
        self.assertEqual((after_gap["lost"], after_gap["gap_frames"]), (True, 1))
        self.assertFalse(next(c for c in tr["crops"] if c["frame"] == 9)["lost"])
        self.assertEqual(tr["kalman_source"], "box_history")
        self.assertIsNotNone(tr["kalman_pred_box"])

    def test_keypoints_velocity_and_short_track_dropped(self):
        c = self.tracks[f"{H.VID}_swap_1_7"]["crops"][0]
        self.assertEqual(c["keypoints"]["n_visible"], 15)
        self.assertEqual(c["keypoints"]["visible_indices"], list(range(15)))
        self.assertEqual(c["velocity"], [1.5, -2.0, 0.1, 0.2])
        # hypo 10 (20x20 px) is too small in every frame: its crops are rejected, and its switch track is dropped
        # with a note (track names depend on switch numbering, so match by hypo id)
        self.assertIn(("10", 0, "too_small"), [(r["track_id"], r["frame"], r["reason"]) for r in self.meta["rejected_crops"]])
        self.assertTrue(any(n["track_id"].endswith("_10") for n in self.meta["identity_notes"]))
        self.assertFalse(any(k.endswith("_10") for k in self.tracks))

    def test_candidate_labels_are_unlabelled_without_annotation(self):
        # ASSOC: ({8}, {2}) maps hypo 8 to GT 2; ({11}, {5,6}) gives hypo 11 two GTs
        t8 = self.tracks[f"{H.VID}_swap_1_c8"]
        self.assertEqual((t8["identity_id"], t8["label_source"]), (None, "unlabelled"))  # no annotation given here
        self.assertEqual(t8["assoc_gt_ids"], [2])
        t11 = self.tracks[f"{H.VID}_swap_1_c11"]
        self.assertEqual(t11["assoc_gt_ids"], [5, 6])

    def test_files_on_disk_per_problem(self):
        self.assertTrue((self.out / "crops" / f"{H.VID}_swap_1" / "8" / "10.jpg").is_file())
        self.assertTrue((self.out / "crops" / f"{H.VID}_swap_1" / "7" / "11.jpg").is_file())
        self.assertEqual(json.loads((self.out / "meta.json").read_text())["n_tracks"], self.meta["n_tracks"])


class TrackRulesTest(unittest.TestCase):
    """min_track_crops on kept crops, no-box notes, candidates only with a kept history track, window default."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = Path(cls.tmp.name) / f"{H.VID}.mp4"
        H.write_video(cls.video)
        cls.tracking, _ = parse_tracking(tracking_text_107(skip={(7, 10)}))
        cls.h2g = parse_associations(H.ASSOC)[0]
        records, _ = build_problems(H.VID, H.ASSOC, H.SWITCHES, H.SWAPS, H.TRACK, cls.tracking)
        cls.problems = number_problems(H.VID, records)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def export(self, name, problems=None, **kw):
        out = Path(self.tmp.name) / name
        args = dict(window=2, crop_size=224, min_box_px=32, source={}, candidates=True, min_track_crops=2,
                    assoc=self.h2g)
        args.update(kw)
        meta = export_video_crops(H.VID, self.video, out, problems or self.problems, self.tracking, **args)
        return out, meta

    def test_min_track_crops_drops_track_and_its_files(self):
        out, meta = self.export("min5", min_track_crops=5)   # track 7 has 4 kept crops
        self.assertNotIn(f"{H.VID}_swap_1_7", [t["track_id"] for t in meta["tracks"]])
        self.assertFalse((out / "crops" / f"{H.VID}_swap_1" / "7").exists())
        note = next(n for n in meta["identity_notes"] if n.get("track_id") == f"{H.VID}_swap_1_7")
        self.assertTrue(note["dropped"])
        self.assertIn("below min_track_crops 5", note["reason"])

    def test_problem_with_no_history_left_writes_no_candidates(self):
        _, meta = self.export("min5b", min_track_crops=5)   # its only history track is dropped
        self.assertEqual([t for t in meta["tracks"] if t["problem_id"] == f"{H.VID}_swap_1" and t["kind"] == "candidate"], [])
        notes = [n["reason"] for n in meta["identity_notes"] if n.get("track_id") is None]
        self.assertIn(f"{H.VID}_swap_1: no history track kept, candidates not written", notes)

    def test_history_hypo_without_box_in_window_is_noted(self):
        pid = f"{H.VID}_swap_9"
        problems = [{"problem_id": pid, "type": "swap", "frame": 10, "hypo_ids": [99], "gt_ids": []}]
        _, meta = self.export("nobox", problems=problems)
        note = next(n for n in meta["identity_notes"] if n.get("track_id") == f"{pid}_99")
        self.assertEqual((note["reason"], note["dropped"]), ("no box in window", True))
        self.assertEqual(meta["tracks"], [])   # no candidates either: no history track

    def test_track_identity_is_most_frequent_crop_label_and_crops_keep_their_own(self):
        box7 = (100.0, 100.0, 50.0, 60.0)
        anns = {8: [("41", box7)], 9: [("41", box7)], 11: [("41", box7)], 12: [("43", box7)]}
        _, meta = self.export("split", annotations=anns)
        t = next(t for t in meta["tracks"] if t["track_id"] == f"{H.VID}_swap_1_7")
        self.assertEqual([c["identity_id"] for c in t["crops"]], ["41", "41", "41", "43"])
        self.assertEqual((t["identity_id"], t["label_source"]), ("41", "annotation_iou"))  # 3 of 4; ties would take the smaller id

    def test_window_default_depends_on_dataset_version_and_mode_is_set(self):
        base = {"eval_all": "e", "out_dir": "o", "algo_root": "a"}
        for extra, want in (({}, 60), ({"dataset_version": 1}, 30), ({"window_frames": 5}, 5)):
            p = Path(self.tmp.name) / "cfg.yaml"
            p.write_text(yaml.safe_dump({**base, **extra}), encoding="utf-8")
            self.assertEqual(load_config(p)["window_frames"], want, extra)
        _, meta = self.export("mode", mode="predictions_v2")
        self.assertEqual(meta["source"]["mode"], "predictions_v2")


class PipelineV2Test(unittest.TestCase):
    def test_dataset_version_2_writes_problem_set_v2_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            from problem_extractor.inputs import load_config
            from problem_extractor.pipeline import run
            tmp = Path(tmp)
            paths = H.make_fixture(tmp / "fx")
            out = tmp / "out"
            cfg = H.write_config(tmp / "cfg.yaml", paths, out, dataset_version=2)
            run(load_config(cfg), cfg)
            self.assertTrue((out / "problem_set_v2" / "videos" / H.VID / "meta.json").is_file())
            self.assertFalse((out / "problem_set").exists())


if __name__ == "__main__":
    unittest.main()
