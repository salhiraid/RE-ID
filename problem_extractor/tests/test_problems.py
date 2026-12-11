import unittest

from problem_extractor.crops import label_for
from problem_extractor.parsers import parse_tracking
from problem_extractor.problems import build_problems, number_problems

from . import helpers as H


class ProblemBuildingTest(unittest.TestCase):
    def setUp(self):
        self.tracking, _ = parse_tracking(H.tracking_text())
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

    def test_switch_gt_rule_and_dedupe(self):
        sw = [p for p in self.problems if p["type"] == "switch"]
        self.assertEqual([(p["frame"], p["hypo_ids"], p["gt_ids"]) for p in sw],
                         [(10, [7, 8], [1]), (20, [7, 11], [1]), (30, [9, 12], [3]),
                          (40, [12, 13], []), (50, [10, 7], [4])])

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
        self.assertEqual(frames, [0, 10, 10])   # switch 1 -> 0; switch and swap at 11 -> 10
        self.assertEqual(info["warnings"], [])

    def test_frame_base_one_drops_event_before_zero(self):
        records, info = build_problems(H.VID, H.ASSOC, "0: 7-->8\n", None, None, self.tracking, 1)
        self.assertEqual(records, [])
        self.assertEqual(len(info["warnings"]), 1)


class LabelTest(unittest.TestCase):
    """Identity label per problem (item 6) and the several-GT switch case (item 7)."""

    def _problem(self, ptype, gts, hypo_ids=(7,), frame=10):
        return {"problem_id": f"101_{ptype}_1", "type": ptype, "frame": frame, "hypo_ids": list(hypo_ids),
                "gt_ids": list(gts), "boxes": []}

    def test_switch_single_gt_labels_every_crop(self):
        self.assertEqual(label_for(self._problem("switch", [4], (7, 8))), ("4", "switch_gt", None))

    def test_switch_several_common_gt_is_ambiguous_and_unlabelled(self):
        identity, src, note = label_for(self._problem("switch", [1, 2], (7, 8)))
        self.assertIsNone(identity)
        self.assertEqual(src, "ambiguous")
        self.assertIn("[1, 2]", note)

    def test_switch_without_gt_is_unknown(self):
        self.assertEqual(label_for(self._problem("switch", [], (7, 8)))[:2], (None, "unknown"))

    def test_swap_uses_gt_of_its_hypo(self):
        self.assertEqual(label_for(self._problem("swap", [1], (7,))), ("1", "swap_gt", None))

    def test_swap_with_none_or_several_gt_is_unknown(self):
        self.assertEqual(label_for(self._problem("swap", [], (7,)))[:2], (None, "unknown"))
        self.assertEqual(label_for(self._problem("swap", [1, 2], (7,)))[:2], (None, "unknown"))

    def test_built_switch_with_two_common_gt_gets_both_ids(self):
        tracking, _ = parse_tracking(H.tracking_text())
        records, _ = build_problems(H.VID, "({7}, {1,2})\n({8}, {1,2})\n", "10: 7-->8\n", None, None, tracking)
        problems = number_problems(H.VID, records)
        self.assertEqual(problems[0]["gt_ids"], [1, 2])
        self.assertEqual(label_for(problems[0])[1], "ambiguous")


if __name__ == "__main__":
    unittest.main()
