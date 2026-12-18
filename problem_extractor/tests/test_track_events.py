"""Track dataset v2: label-run splitting of mixed hypotheses, per-crop events, video-level problems with history."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from problem_extractor.inputs import load_config
from problem_extractor.track_dataset import events_of, crop_events, label_runs, run

from . import helpers as H

WINDOW = 2
# hypo 1: still box, GT 7 on frames 0-5 and GT 8 on 6-11 (a swap at 6); hypo 2: moves 10 px/frame, GT 9, no box at frame 4;
# hypo 3: frames 3-8, no annotation; hypo 4: one box at frame 6 (a candidate); hypo 5: no tracking at all
BOX = {1: lambda f: (100, 100, 60, 60), 2: lambda f: (300 + 10 * f, 100, 60, 60), 3: lambda f: (400, 200, 60, 60),
       4: lambda f: (500, 50, 60, 60)}
FRAMES = {1: range(0, 12), 2: [f for f in range(0, 12) if f != 4], 3: range(3, 9), 4: [6]}
ANN = {"7": (1, range(0, 6)), "8": (1, range(6, 12)), "9": (2, range(0, 12))}
PROBLEMS = [
    {"problem_id": "101_swap_1", "type": "swap", "frame": 6, "hypo_ids": [1], "gt_ids": [7, 8], "boxes": []},
    {"problem_id": "101_switch_1", "type": "switch", "frame": 3, "hypo_ids": [2, 3], "gt_ids": [9], "boxes": []},
    {"problem_id": "101_switch_2", "type": "switch", "frame": None, "hypo_ids": [2, 5], "gt_ids": [9], "boxes": [],
     "note": "switch hypo 5 has no box"},
    {"problem_id": "101_miss_cov_1", "type": "miss_cov", "frame": None, "hypo_ids": [], "gt_ids": [4], "boxes": []},
]


def crops(labels):
    return [{"frame": f, "identity_id": lab} for f, lab in enumerate(labels)]


def split(labels, n=3):
    return [[c["frame"] for c in r] for r in label_runs(crops(labels), n)]


class LabelRunsTest(unittest.TestCase):
    def test_single_run(self):
        self.assertEqual(split(["7"] * 5), [[0, 1, 2, 3, 4]])

    def test_two_runs(self):
        self.assertEqual(split(["7"] * 3 + ["8"] * 4), [[0, 1, 2], [3, 4, 5, 6]])

    def test_short_flicker_run_is_merged_into_the_previous_run_and_labels_are_kept(self):
        cs = crops(["7"] * 4 + ["8"] + ["7"] * 4)
        runs = label_runs(cs, 3)
        self.assertEqual([[c["frame"] for c in r] for r in runs], [list(range(9))])
        self.assertEqual(cs[4]["identity_id"], "8")

    def test_short_first_run_goes_to_the_next_run(self):
        self.assertEqual(split(["8"] + ["7"] * 4), [[0, 1, 2, 3, 4]])

    def test_short_last_run_goes_to_the_previous_run(self):
        self.assertEqual(split(["7"] * 4 + ["8", "8"]), [[0, 1, 2, 3, 4, 5]])

    def test_null_crops_join_the_previous_run_or_the_next_if_none_before(self):
        self.assertEqual(split([None, "7", "7", "7", None, "8", "8", "8", None]), [[0, 1, 2, 3, 4], [5, 6, 7, 8]])

    def test_unlabelled_hypothesis_is_one_run(self):
        self.assertEqual(split([None] * 4), [[0, 1, 2, 3]])

    def test_flickering_runs_end_as_two_tracks_not_one(self):
        # the shortest run goes first, into its longer neighbour (previous on a tie): B B C -> B, then the last B B C -> B
        self.assertEqual(split(["A"] * 3 + ["B"] * 2 + ["C"] + ["B"] * 2 + ["C"] + ["B"] * 2),
                         [[0, 1, 2], list(range(3, 11))])

    def test_alternating_single_crops_end_as_one_track(self):
        self.assertEqual(split(["1", "2"] * 3), [list(range(6))])

    def test_result_does_not_depend_on_where_the_short_runs_are(self):
        # same runs (A4 B1 C2 B4) in the order they appear and mirrored: the mirror image of the result
        seq = ["A"] * 4 + ["B"] + ["C"] * 2 + ["B"] * 4
        fwd = [len(r) for r in split(seq)]
        bwd = [len(r) for r in split(seq[::-1])]
        self.assertEqual(fwd, [7, 4])  # B and C go to the A run, the last B run stays
        self.assertEqual(bwd, fwd[::-1])

    def test_min_one_keeps_every_run(self):
        self.assertEqual(split(["7", "8", "7"], n=1), [[0], [1], [2]])


class EventRoleTest(unittest.TestCase):
    index = crop_events(PROBLEMS, WINDOW)

    def ev(self, h, f):
        return [(e["problem_id"], e["role"], e["offset"]) for e in events_of(h, f, self.index, WINDOW)]

    def test_history_inside_the_window_only(self):
        self.assertEqual(self.ev(1, 4), [("101_swap_1", "history", -2)])
        self.assertEqual(self.ev(1, 8), [("101_swap_1", "history", 2)])
        self.assertEqual(self.ev(1, 9), [])

    def test_candidate_at_T_for_hypotheses_not_in_hypo_ids(self):
        self.assertEqual(self.ev(4, 6), [("101_swap_1", "candidate", 0)])
        self.assertEqual(self.ev(1, 3), [("101_switch_1", "candidate", 0)])  # h1 is not in switch_1 and T = 3
        self.assertEqual(self.ev(4, 5), [])  # not at T

    def test_no_events_for_frame_null_or_other_types(self):
        for h in (2, 5):
            self.assertNotIn("101_switch_2", [e[0] for f in range(12) for e in self.ev(h, f)])
        self.assertFalse([e for h in range(6) for f in range(12) for e in self.ev(h, f) if "miss_cov" in e[0]])


class TrackEventsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = t = Path(tempfile.mkdtemp(prefix="probex_events_"))
        for d in ("tracking", "videos", "annotation", "problems/101", "empty"):
            (t / d).mkdir(parents=True)
        lines = ["# frame id x y w h"]
        for h, frames in FRAMES.items():
            lines += [H.prediction_line(f, h, BOX[h](f)) for f in frames]
        (t / "tracking" / "101.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        H.write_video(t / "videos" / "101.mp4")
        tr = ""
        for aid, (h, frames) in ANN.items():
            boxes = "".join(f'<box frame="{f}" keyframe="1" outside="0" occluded="0" xtl="{BOX[h](f)[0]}" ytl="{BOX[h](f)[1]}" '
                            f'xbr="{BOX[h](f)[0] + 60}" ybr="{BOX[h](f)[1] + 60}" z_order="0"></box>' for f in frames)
            tr += f'<track id="{aid}" label="car" source="manual">{boxes}</track>'
        (t / "annotation" / "101.xml").write_text(f"<annotations><version>1.1</version>{tr}</annotations>\n", encoding="utf-8")
        (t / "problems" / "101" / "problems.json").write_text(json.dumps(PROBLEMS), encoding="utf-8")
        cls.root, cls.meta = cls.build("main")
        cls.root_nosplit, cls.meta_nosplit = cls.build("nosplit", split_mixed_tracks=False)
        cls.root_nop, cls.meta_nop = cls.build("noproblems", problems_dir=str(t / "empty"))

    @classmethod
    def build(cls, name, **extra):
        t = cls.tmp
        cfg = {"eval_all": str(t), "tracking_dir": str(t / "tracking"), "videos_dir": str(t / "videos"),
               "annotation_dir": str(t / "annotation"), "out_dir": str(t / name), "frame_base": 0, "crop_size": 224,
               "min_box_px": 32, "window_frames": WINDOW, "problems_dir": str(t / "problems"), "overwrite": False, **extra}
        (t / f"{name}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        run(load_config(t / f"{name}.yaml"))
        root = t / name / "track_set"
        return root, json.loads((root / "videos" / "101" / "meta.json").read_text())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def track(self, tid, meta=None):
        return next(t for t in (meta or self.meta)["tracks"] if t["track_id"] == tid)

    def test_meta_fields(self):
        m = self.meta
        self.assertEqual(m["site"], "101")
        self.assertEqual(m["window_frames"], WINDOW)
        self.assertEqual((m["track_set_version"], m["split_mixed_tracks"], m["n_hypotheses"], m["n_split_hypotheses"]),
                         (2, True, 4, 1))
        self.assertEqual(m["n_tracks"], 5)
        self.assertEqual(m["n_crops"], 12 + 11 + 6 + 1)
        self.assertEqual((self.meta_nosplit["split_mixed_tracks"], self.meta_nosplit["n_split_hypotheses"]), (False, 0))

    def test_mixed_hypothesis_is_split_in_two_tracks_sharing_the_crop_folder(self):
        a, b = self.track("1_s1"), self.track("1_s2")
        self.assertEqual([(t["hypo_id"], t["tracklet_id"], t["identity_id"], t["segment"]) for t in (a, b)],
                         [(1, "101_1_s1", "7", {"index": 1, "n_segments": 2}), (1, "101_1_s2", "8", {"index": 2, "n_segments": 2})])
        self.assertEqual([c["frame"] for c in a["crops"]], list(range(6)))
        self.assertEqual([c["frame"] for c in b["crops"]], list(range(6, 12)))
        self.assertTrue(all(c["crop_file"] == f"crops/1/{c['frame']}.jpg" for t in (a, b) for c in t["crops"]))
        self.assertTrue(all((self.root / "videos" / "101" / c["crop_file"]).is_file() for c in a["crops"] + b["crops"]))

    def test_plain_hypotheses_keep_their_id_and_have_no_segment(self):
        for h, ident in (("2", "9"), ("3", None), ("4", None)):
            t = self.track(h)
            self.assertEqual((t["hypo_id"], t["tracklet_id"], t["identity_id"]), (int(h), f"101_{h}", ident))
            self.assertNotIn("segment", t)

    def test_no_split_option_gives_one_track_per_hypothesis(self):
        t = self.track("1", self.meta_nosplit)
        self.assertEqual((len(t["crops"]), t["identity_id"], t["hypo_id"]), (12, "7", 1))
        self.assertEqual(self.meta_nosplit["n_tracks"], 4)

    def test_kit_loader_accepts_the_split_tracks(self):
        kit = H.REPO / "reid_eval_kit"
        if str(kit) not in sys.path:
            sys.path.insert(0, str(kit))
        from reid_data import load_dataset
        recs = load_dataset(self.root, verbose=False)
        self.assertEqual(len(recs), self.meta["n_crops"])
        self.assertEqual(len({r.crop_uid for r in recs}), len(recs))
        self.assertEqual({r.identity_id for r in recs if r.tracklet_id == "101_1_s1"}, {"7"})
        self.assertEqual({r.identity_id for r in recs if r.tracklet_id == "101_1_s2"}, {"8"})
        self.assertEqual({r.identity_id for r in recs if r.tracklet_id == "101_3"}, {"101_3"})  # unlabelled: tracklet id

    def crop_events(self, tid, frame):
        c = next(c for c in self.track(tid)["crops"] if c["frame"] == frame)
        return [(e["problem_id"], e["role"], e["offset"]) for e in c["events"]]

    def test_crop_events_roles(self):
        self.assertEqual(self.crop_events("1_s1", 4), [("101_swap_1", "history", -2)])
        self.assertEqual(self.crop_events("1_s2", 8), [("101_swap_1", "history", 2)])
        self.assertEqual(self.crop_events("1_s2", 9), [])
        self.assertEqual(self.crop_events("1_s1", 3), [("101_switch_1", "candidate", 0)])  # h1 is not in switch_1: T = 3
        self.assertEqual(self.crop_events("2", 1), [("101_switch_1", "history", -2)])
        self.assertEqual(self.crop_events("3", 5), [("101_switch_1", "history", 2)])
        self.assertEqual(self.crop_events("4", 6), [("101_swap_1", "candidate", 0)])
        self.assertEqual(self.crop_events("2", 6), [("101_swap_1", "candidate", 0)])

    def test_frame_null_problems_are_listed_without_crop_events(self):
        ids = {e[0] for t in self.meta["tracks"] for c in t["crops"] for e in self.crop_events(t["track_id"], c["frame"])}
        self.assertEqual(ids, {"101_swap_1", "101_switch_1"})
        by_id = {p["problem_id"]: p for p in self.meta["problems"]}
        self.assertEqual(list(by_id), [p["problem_id"] for p in PROBLEMS])
        self.assertNotIn("history", by_id["101_switch_2"])
        self.assertEqual(by_id["101_switch_2"]["note"], "switch hypo 5 has no box")
        self.assertNotIn("history", by_id["101_miss_cov_1"])
        self.assertEqual((by_id["101_miss_cov_1"]["frame"], by_id["101_miss_cov_1"]["gt_ids"]), (None, [4]))

    def test_history_fields(self):
        p = {p["problem_id"]: p for p in self.meta["problems"]}
        swap = p["101_swap_1"]["history"]
        self.assertEqual(swap["1"], {"kalman_pred_box": [100, 100, 60, 60], "lost_frames": [],
                                     "frames_with_box": [4, 5, 6, 7, 8]})
        sw = p["101_switch_1"]
        self.assertEqual((sw["note"], sw["frame"], sw["hypo_ids"]), (None, 3, [2, 3]))
        h2, h3 = sw["history"]["2"], sw["history"]["3"]
        self.assertEqual(h2["kalman_pred_box"], [330, 100, 60, 60])  # 10 px / frame from the boxes at 0, 1, 2
        self.assertEqual((h2["lost_frames"], h2["frames_with_box"]), ([4], [1, 2, 3, 5]))
        self.assertEqual(h3, {"kalman_pred_box": None, "lost_frames": [], "frames_with_box": [3, 4, 5]})

    def test_missing_problems_json_gives_an_empty_list_and_no_events(self):
        self.assertEqual(self.meta_nop["problems"], [])
        self.assertTrue(all(c["events"] == [] for t in self.meta_nop["tracks"] for c in t["crops"]))


class ResumeTest(unittest.TestCase):
    """--resume keeps finished videos, rebuilds a video without meta.json in place, and rewrites a complete summary."""

    def test_resume_skips_finished_videos_and_redoes_the_unfinished_one(self):
        t = Path(tempfile.mkdtemp(prefix="probex_resume_"))
        self.addCleanup(shutil.rmtree, t, ignore_errors=True)
        for d in ("tracking", "videos", "annotation"):
            (t / d).mkdir()
        lines = ["# frame id x y w h"] + [H.prediction_line(f, 1, (100, 100, 60, 60)) for f in range(6)]
        for vid in ("101", "102"):
            (t / "tracking" / f"{vid}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            H.write_video(t / "videos" / f"{vid}.mp4")
        cfg = {"eval_all": str(t), "tracking_dir": str(t / "tracking"), "videos_dir": str(t / "videos"),
               "out_dir": str(t / "out"), "frame_base": 0, "crop_size": 224, "min_box_px": 32, "overwrite": False}
        (t / "cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        run(load_config(t / "cfg.yaml"))
        root = t / "out" / "track_set"
        with self.assertRaises(SystemExit):  # without resume an existing track_set is refused
            run(load_config(t / "cfg.yaml"))
        done = root / "videos" / "101" / "meta.json"
        before = done.stat().st_mtime_ns
        (root / "videos" / "102" / "meta.json").unlink()  # a crash before the last write
        (root / "videos" / "102" / "crops" / "1" / "3.jpg").unlink()
        (root / "summary.json").unlink()
        s = run({**load_config(t / "cfg.yaml"), "resume": True})
        self.assertEqual(done.stat().st_mtime_ns, before)
        self.assertTrue((root / "videos" / "102" / "meta.json").is_file())
        self.assertTrue((root / "videos" / "102" / "crops" / "1" / "3.jpg").is_file())
        self.assertEqual(sorted(s["videos"]), ["101", "102"])
        self.assertEqual(json.loads((root / "summary.json").read_text())["n_crops"], 12)


if __name__ == "__main__":
    unittest.main()
