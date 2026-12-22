import unittest

from problem_extractor.parsers import parse_tracking
from problem_extractor.problems import NOTE_LONE, NOTE_OLD_BEFORE_0, build_problems, number_problems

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
        self.assertEqual(s["last_old_frame"], 9)
        self.assertEqual(s["problems_version"], 2)
        self.assertEqual(s["boxes"], [{"hypo_id": 7, "frame": 10, "box": [100.0, 100.0, 50.0, 60.0]},
                                      {"hypo_id": 7, "frame": 9, "box": [100.0, 100.0, 50.0, 60.0], "which": "last_old"}])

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
        records, info = build_problems(H.VID, H.ASSOC, "11: 7-->8\n1: 7-->8\n", "10 7\n11 7\n", None, self.tracking, 1)
        frames = sorted(r["frame"] for r in records)
        self.assertEqual(frames, [10, 10, 10])  # swap pair (10, 11) -> last old 9, event 10; both switches take T from the tracking file, not K
        self.assertEqual(sorted(r["gt_ids"][0] for r in records if r["type"] == "switch"), [1, 11])  # K not shifted
        self.assertEqual(info["warnings"], [])
        self.assertEqual([r["last_old_frame"] for r in records if r["type"] == "swap"], [9])

    def test_frame_base_one_drops_swap_before_zero_but_not_switch_K(self):
        records, info = build_problems(H.VID, H.ASSOC, "0: 7-->8\n", "0 7\n", None, self.tracking, 1)
        self.assertEqual([(r["type"], r["frame"], r["gt_ids"]) for r in records], [("switch", 10, [0])])
        self.assertEqual(len(info["warnings"]), 1)

    def test_swaps_pair_per_hypothesis_sorted(self):
        # entries of two hypotheses interleaved and unsorted: pairs (a, b) per hypothesis, event frame = b
        records, info = build_problems(H.VID, H.ASSOC, None, "30 8\n10 7\n9 7\n31 8\n20 7\n21 7\n", None, self.tracking)
        self.assertEqual([(r["hypo_ids"], r["last_old_frame"], r["frame"]) for r in records],
                         [([7], 9, 10), ([7], 20, 21), ([8], 30, 31)])
        self.assertEqual(info["warnings"], [])

    def test_unpaired_swap_entry_is_an_event_with_a_note_and_a_warning(self):
        records, info = build_problems(H.VID, H.ASSOC, None, "9 7\n10 7\n20 7\n", None, self.tracking)
        un = [r for r in records if r["last_old_frame"] is None]
        self.assertEqual([(r["frame"], r["note"]) for r in un], [(20, NOTE_LONE)])
        self.assertEqual(len(info["warnings"]), 1)
        self.assertIn("lone entry", info["warnings"][0])
        probs = number_problems(H.VID, records)
        self.assertEqual([(p["frame"], p["last_old_frame"]) for p in probs], [(10, 9), (20, None)])
        self.assertEqual(probs[1]["note"], NOTE_LONE)

    def test_one_missing_entry_does_not_shift_the_later_pairs(self):
        # h173 style: 705 lost its partner 706; (713, 714) is a pair, 705 is a lone entry
        records, info = build_problems(H.VID, H.ASSOC, None, "20 7\n30 7\n31 7\n", None, self.tracking)
        self.assertEqual([(r["last_old_frame"], r["frame"], r.get("note")) for r in records],
                         [(None, 20, NOTE_LONE), (30, 31, None)])
        self.assertEqual(len(info["warnings"]), 1)

    def test_pair_must_be_consecutive_tracked_frames(self):
        # 9 and 12 are not adjacent frames of h7: two lone entries, not a pair
        records, _ = build_problems(H.VID, H.ASSOC, None, "9 7\n12 7\n", None, self.tracking)
        self.assertEqual([(r["last_old_frame"], r["frame"]) for r in records], [(None, 9), (None, 12)])
        # a gap in the hypothesis' own tracking: 9 and 12 are consecutive tracked frames then
        tracking = {7: {f: b for f, b in self.tracking[7].items() if f not in (10, 11)}}
        records, _ = build_problems(H.VID, H.ASSOC, None, "9 7\n12 7\n", None, tracking)
        self.assertEqual([(r["last_old_frame"], r["frame"]) for r in records], [(9, 12)])

    def test_one_frame_label_b_is_also_the_next_a(self):
        # label A until 9, B only at 10, A again from 11: entries 9, 10, 10, 11 (the parser drops the repeated 10)
        records, info = build_problems(H.VID, H.ASSOC, None, "9 7\n10 7\n10 7\n11 7\n", None, self.tracking)
        self.assertEqual([(r["last_old_frame"], r["frame"], r.get("note")) for r in records], [(9, 10, None), (10, 11, None)])
        self.assertEqual(info["warnings"], [])

    def test_paired_swap_with_last_old_frame_before_zero_keeps_the_event(self):
        records, info = build_problems(H.VID, H.ASSOC, None, "0 7\n1 7\n", None, self.tracking, 1)
        self.assertEqual([(r["last_old_frame"], r["frame"], r["note"]) for r in records], [(None, 0, NOTE_OLD_BEFORE_0)])
        self.assertEqual(len(info["warnings"]), 1)
        self.assertIn("before 0", info["warnings"][0])

    def test_swap_history_window_reaches_back_to_the_last_old_frame(self):
        from problem_extractor.crops import plan_requests
        from problem_extractor.track_dataset import crop_events, events_of
        swap = {"problem_id": "p", "type": "swap", "frame": 20, "last_old_frame": 14, "hypo_ids": [7], "gt_ids": [], "boxes": []}
        frames = sorted(f for (_, _, f) in plan_requests([swap], self.tracking, 2, False))
        self.assertEqual(frames, list(range(14, 23)))                        # the window T-2..T+2 extended back to the last old frame
        idx = crop_events([swap], 2)
        self.assertEqual([e["offset"] for f in (13, 14, 17) for e in events_of(7, f, idx, 2)], [-6, -3])   # 13 is before a: out
        self.assertEqual(len(plan_requests([{**swap, "last_old_frame": None}], self.tracking, 2, False)), 5)


if __name__ == "__main__":
    unittest.main()
