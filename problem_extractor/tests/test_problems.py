import unittest

from problem_extractor.parsers import parse_tracking
from problem_extractor.problems import build_problems, number_problems

from . import helpers as H


class ProblemBuildingTest(unittest.TestCase):
    def setUp(self):
        self.tracking, _ = parse_tracking(H.tracking_text(H.SWITCH_START))
        self.records, self.info = build_problems(H.VID, H.ASSOC, H.SWITCHES, H.SWAPS, H.TRACK, self.tracking)
        self.problems = number_problems(H.VID, self.records)

    def by_id(self, pid):
        return next(p for p in self.problems if p["problem_id"] == pid)

    def test_swap_at_frame_10_one_record_with_boxes(self):
        swaps = [p for p in self.problems if p["type"] == "swap"]
        self.assertEqual(len(swaps), 1)
        s = swaps[0]
        self.assertEqual(s["problem_id"], "101_swap_1")
        self.assertEqual(s["frame"], 10)
        self.assertEqual(s["hypo_ids"], [7])
        self.assertEqual(s["gt_ids"], [1])
        self.assertEqual(s["boxes"], [{"hypo_id": 7, "frame": 10, "box": [100.0, 100.0, 50.0, 60.0]}])

    def test_counts_per_type(self):
        counts = {}
        for p in self.problems:
            counts[p["type"]] = counts.get(p["type"], 0) + 1
        self.assertEqual(counts, {"swap": 1, "switch": 5, "miss_cov": 2, "miss_ss": 1, "precision": 2})

    def test_switch_K_is_gt_id_T_is_first_frame_of_h2_and_dedupe(self):
        # K (gt_ids) is an annotation id, never a frame; T = first frame of h2 in the tracking file
        sw = [p for p in self.problems if p["type"] == "switch"]
        self.assertEqual([(p["frame"], p["hypo_ids"], p["gt_ids"]) for p in sw],
                         [(0, [10, 7], [50]), (10, [7, 8], [10]), (20, [7, 11], [20]),
                          (30, [9, 12], [30]), (40, [12, 13], [40])])
        self.assertTrue(all("note" not in p for p in sw))  # every switch here has a box for h2

    def test_miss_and_precision_boxes_first_last(self):
        m = self.by_id("101_miss_cov_1")
        self.assertIsNone(m["frame"])
        self.assertEqual(m["gt_ids"], [3])
        self.assertEqual(m["hypo_ids"], [9])
        self.assertEqual([(b["frame"], b["which"]) for b in m["boxes"]], [(0, "first"), (59, "last")])
        p = self.by_id("101_precision_2")
        self.assertEqual(p["hypo_ids"], [10])
        self.assertEqual(p["gt_ids"], [4])

    def test_missing_hypo_gives_empty_boxes(self):
        records, _ = build_problems(H.VID, "({99}, {7})", None, None, "Recall Missed GT ids (due to coverage) : 7\n", self.tracking)
        self.assertEqual(records[0]["hypo_ids"], [99])  # associated hypo that is not in the tracking file
        self.assertEqual(records[0]["boxes"], [])

    def test_frame_base_one_shifts_eval_frames(self):
        records, info = build_problems(H.VID, H.ASSOC, "11: 7-->8\n1: 7-->8\n", "11 7\n", None, self.tracking, 1)
        frames = sorted(r["frame"] for r in records)
        self.assertEqual(frames, [10, 10, 10])  # swap 11 -> 10; both switches take T from the tracking file, not K
        self.assertEqual(sorted(r["gt_ids"][0] for r in records if r["type"] == "switch"), [1, 11])  # K not shifted
        self.assertEqual(info["warnings"], [])

    def test_frame_base_one_drops_swap_before_zero_but_not_switch_K(self):
        records, info = build_problems(H.VID, H.ASSOC, "0: 7-->8\n", "0 7\n", None, self.tracking, 1)
        self.assertEqual([(r["type"], r["frame"], r["gt_ids"]) for r in records], [("switch", 10, [0])])
        self.assertEqual(len(info["warnings"]), 1)


if __name__ == "__main__":
    unittest.main()
