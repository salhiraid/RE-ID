"""Crop labels by annotation IoU (docs/PROBLEM_REID_V2.md section 5b): parsing, best IoU, threshold, track rule."""
import unittest

from problem_extractor.annotations import annotation_id, iou, parse_annotations
from problem_extractor.crops import track_identity
from problem_extractor.parsers import Pred

from . import helpers as H


class AnnotationParseTest(unittest.TestCase):
    def test_boxes_per_frame_and_outside_frames_skipped(self):
        anns = parse_annotations(H.annotation_xml())
        self.assertEqual(anns[5], [("41", (100.0, 100.0, 50.0, 60.0)), ("42", (300.0, 150.0, 60.0, 80.0))])
        self.assertTrue(all(aid != "43" for frame in anns for aid, _ in anns[frame]))  # 43 only has outside frames

    def test_iou(self):
        self.assertEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 0, 10, 10)), 50 / 150)
        self.assertEqual(iou((0, 0, 10, 10), (20, 20, 5, 5)), 0.0)


class AnnotationIdTest(unittest.TestCase):
    def setUp(self):
        self.anns = {7: [("3", (0, 0, 10, 10)), ("4", (2, 0, 10, 10))]}

    def test_best_iou_wins_when_several_reach_the_threshold(self):
        self.assertEqual(annotation_id(self.anns, 7, (0, 0, 10, 10)), "3")   # IoU 1.0 with 3, 0.67 with 4
        self.assertEqual(annotation_id(self.anns, 7, (2, 0, 10, 10)), "4")   # IoU 1.0 with 4, 0.67 with 3

    def test_threshold_is_0_5(self):
        self.assertEqual(annotation_id(self.anns, 7, (6, 0, 10, 10)), None)  # IoU 0.25 with 3, 0.43 with 4
        self.assertEqual(annotation_id({7: [("9", (0, 0, 10, 10))]}, 7, (0, 0, 10, 5)), "9")  # IoU 0.5 exactly

    def test_other_frame_or_no_overlap_is_unlabelled(self):
        self.assertIsNone(annotation_id(self.anns, 8, (0, 0, 10, 10)))
        self.assertIsNone(annotation_id(self.anns, 7, (50, 50, 10, 10)))

    def test_ties_go_to_the_smaller_annotation_id(self):
        self.assertEqual(annotation_id({7: [("8", (0, 0, 10, 10)), ("5", (0, 0, 10, 10))]}, 7, (0, 0, 10, 10)), "5")


class TrackIdentityTest(unittest.TestCase):
    def test_most_frequent_id_of_the_crops_and_null_when_none(self):
        self.assertEqual(track_identity(["3", None, "4", "3"]), "3")
        self.assertEqual(track_identity(["3", "4"]), "3")       # tie: smaller id
        self.assertIsNone(track_identity([None, None]))
        self.assertIsNone(track_identity([]))


if __name__ == "__main__":
    unittest.main()
