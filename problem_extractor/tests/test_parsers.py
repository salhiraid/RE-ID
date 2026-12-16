import shutil
import tempfile
import unittest
from pathlib import Path

from problem_extractor.inputs import (eval_ids, find_eval_files, find_tracking_file, find_video, read_csv_ids,
                                      tracking_index, video_index)
from problem_extractor.parsers import (parse_associations, parse_switches, parse_swaps, parse_track_summary,
                                       parse_tracking)
from problem_extractor.problems import switch_check


class AssociationsTest(unittest.TestCase):
    def test_maps_both_directions_and_skips_bad_lines(self):
        h2g, g2h, bad = parse_associations("({1,2}, {10})\n({3}, {})\nnot a pair\n")
        self.assertEqual(h2g[1], {10})
        self.assertEqual(h2g[2], {10})
        self.assertEqual(h2g[3], set())
        self.assertEqual(g2h[10], {1, 2})
        self.assertEqual(bad, 1)


class SwitchesTest(unittest.TestCase):
    def test_lines_and_bad_count(self):
        events, bad = parse_switches("10: 7-->8\n20: 3-->4\njunk\n")
        self.assertEqual(events, [(10, 7, 8), (20, 3, 4)])
        self.assertEqual(bad, 1)

    def test_switch_check_logs_gt_of_both_hypos_and_whether_K_is_among_them(self):
        h2g = {1: {10}, 2: {11, 12}, 3: set()}
        ok = switch_check(10, 1, 2, h2g)
        self.assertEqual((ok["gt_h1"], ok["gt_h2"], ok["mismatch"]), ([10], [11, 12], False))
        self.assertTrue(switch_check(13, 1, 2, h2g)["mismatch"])      # K=13 is neither hypo's GT
        self.assertFalse(switch_check(12, 1, 2, h2g)["mismatch"])     # K among h2's GTs is enough
        self.assertTrue(switch_check(10, 3, 4, h2g)["mismatch"])      # no GT on either side


class SwapsTest(unittest.TestCase):
    def test_quoted_format_with_comments_and_dedupe(self):
        text = '% header\n"clip_a.mp4" 10 7\n"clip_a.mp4" 10 7\n"clip_b.mp4" 55 3\n'
        self.assertEqual(parse_swaps(text), [(10, 7), (55, 3)])

    def test_dict_literal(self):
        self.assertEqual(parse_swaps("{'clip_a': [(10, 7), (12, 7)], 'clip_b': [[30, 2]]}"),
                         [(10, 7), (12, 7), (30, 2)])

    def test_dict_literal_bad_shape_raises(self):
        with self.assertRaises(ValueError):
            parse_swaps("{'clip_a': 5}")

    def test_free_lines_frame_then_ids(self):
        self.assertEqual(parse_swaps("10 7\n20 8 9\n"), [(10, 7), (20, 8), (20, 9)])


class TrackSummaryTest(unittest.TestCase):
    def test_lists_and_precision_union(self):
        text = ("Recall Missed GT ids (due to coverage) : 3;4\n"
                "Recall Missed GT ids (due to late init) :\n"
                "Recall Missed GT ids (due to Switch/Swap) : 5\n"
                "Number of missed GT ids (due to Switch/Swap) : 1\n"
                "Precision problematic Hypothesis ids : 9;10\n"
                "Precision False hypo ids : 10;11\n")
        s = parse_track_summary(text)
        self.assertEqual(s["missed_cov"], [3, 4])
        self.assertEqual(s["missed_init"], [])
        self.assertEqual(s["missed_ss"], [5])
        self.assertIsNone(s["missed_ss_count"])  # spec regex has no whitespace allowed after the colon (see docs open questions)
        self.assertEqual(parse_track_summary("Number of missed GT ids (due to Switch/Swap):2\n")["missed_ss_count"], 2)
        self.assertEqual(s["precision"], [9, 10, 11])


EXACT_LINE = "0 7 100 100 50 60 0.9 car 1 2 [31 x: visibility 100 100] 1.5 -2.0 0.1 0.2"


class TrackingTest(unittest.TestCase):
    def test_exact_line_shape(self):
        boxes, bad = parse_tracking(EXACT_LINE + "\n")
        self.assertEqual(bad, 1)                   # 22 columns, not 107: box kept, counted bad
        p = boxes[7][0]
        self.assertEqual((p.x, p.y, p.w, p.h), (100.0, 100.0, 50.0, 60.0))
        self.assertEqual(p.score, 0.9)
        self.assertEqual(p.category, "car")  # kept as text

    def test_category_is_text_not_number(self):
        boxes, _ = parse_tracking("0 7 1 2 3 4 0.5 2 1 2\n")
        self.assertEqual(boxes[7][0].category, "2")

    def test_extra_tokens_ignored_whatever_their_number(self):
        for extra in ("", " 1", " [31 x: visibility 100 100]", " [31 x: visibility 100 100] 1.5 -2.0 0.1 0.2 junk 9 9 9"):
            boxes, bad = parse_tracking(f"0 7 100 100 50 60 0.9 car 1 2{extra}\n")
            self.assertEqual(bad, 1, extra)        # not 107 columns: counted bad, box kept
            p = boxes[7][0]
            self.assertEqual((p.x, p.y, p.w, p.h, p.score, p.category), (100.0, 100.0, 50.0, 60.0, 0.9, "car"), extra)

    def test_first_box_per_frame_kept_and_bad_lines_counted(self):
        text = "# comment\n" + EXACT_LINE + "\n1 7 11 21 30 40 0.9 car 1 2\n0 7 99 99 1 1 0.9 car 1 2\n" \
               "0 7 1 2 3 4 0.9\n0 7 1 2 3 4 high car 1 2\nshort 1\n"
        boxes, bad = parse_tracking(text)
        self.assertEqual(boxes[7][0].x, 100.0)     # the first frame-0 line wins
        self.assertEqual(boxes[7][1].x, 11.0)
        self.assertEqual(bad, 6)                   # EXACT_LINE and two 10-column lines (not 107), 7 columns, non-numeric score, short line

    def test_frame_base_one_shifts_to_zero_based(self):
        boxes, bad = parse_tracking("1 7 1 2 3 4 0.9 car 1 2\n2 7 5 6 3 4 0.9 car 1 2\n", frame_base=1)
        self.assertEqual(sorted(boxes[7]), [0, 1])
        self.assertEqual(boxes[7][1].x, 5.0)
        self.assertEqual(bad, 2)                   # both lines have 10 columns, not 107
        _, bad = parse_tracking("0 7 1 2 3 4 0.9 car 1 2\n", frame_base=1)
        self.assertEqual(bad, 1)                   # frame -1 after the shift


class FileDiscoveryTest(unittest.TestCase):
    def test_video_id_is_the_file_stem_and_ambiguity_raises(self):
        with tempfile.TemporaryDirectory() as td:
            algo = Path(td)
            (algo / "tracking_all" / "a").mkdir(parents=True)
            (algo / "tracking_all" / "a" / "run_7_20240101.txt").write_text("")
            (algo / "tracking_all" / "a" / "20240102.txt").write_text("")
            idx = tracking_index(algo / "tracking_all")
            self.assertEqual(sorted(idx), ["20240102", "run_7_20240101"])
            self.assertIsNotNone(find_tracking_file(idx, "run_7_20240101"))
            self.assertIsNone(find_tracking_file(idx, "20240101"))  # no numeric-token matching any more
            (algo / "tracking_all" / "b").mkdir(parents=True)
            (algo / "tracking_all" / "b" / "20240102.txt").write_text("")
            with self.assertRaises(ValueError):
                find_tracking_file(tracking_index(algo / "tracking_all"), "20240102")

    def test_eval_ids_from_file_names(self):
        with tempfile.TemporaryDirectory() as td:
            e = Path(td)
            (e / "5_vehicle.swaps.txt").write_text("")
            (e / "6.track.txt").write_text("")
            (e / "notes.txt").write_text("")
            self.assertEqual(eval_ids(e), {"5", "6"})
            self.assertEqual(eval_ids(e / "missing"), set())

    def test_eval_names_vehicle_suffix(self):
        with tempfile.TemporaryDirectory() as td:
            e = Path(td)
            (e / "5_vehicle.swaps.txt").write_text("")
            (e / "5.track.txt").write_text("")
            f = find_eval_files(e, "5")
            self.assertEqual(f["swaps"].name, "5_vehicle.swaps.txt")
            self.assertEqual(f["track"].name, "5.track.txt")
            self.assertIsNone(f["list_associations"])

    def test_video_lookup_by_id_case_insensitive_ext_and_one_subfolder(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "sub").mkdir()
            (root / "sub" / "5.MP4").write_text("")
            (root / "6.Mov").write_text("")
            (root / "7.txt").write_text("")
            (root / "sub" / "deeper").mkdir()
            (root / "sub" / "deeper" / "8.mp4").write_text("")   # two levels down: not searched
            idx = video_index(root)
            self.assertEqual(find_video(idx, "5"), root / "sub" / "5.MP4")
            self.assertEqual(find_video(idx, "6"), root / "6.Mov")
            self.assertIsNone(find_video(idx, "7"))
            self.assertIsNone(find_video(idx, "8"))
            self.assertIsNone(find_video(video_index(root / "missing"), "5"))

    def test_video_top_level_wins_and_duplicates_in_one_level_raise(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "sub").mkdir()
            (root / "sub" / "5.mp4").write_text("")
            (root / "5.avi").write_text("")
            self.assertEqual(find_video(video_index(root), "5"), root / "5.avi")
            (root / "a").mkdir()
            (root / "b").mkdir()
            (root / "a" / "9.mp4").write_text("")
            (root / "b" / "9.mp4").write_text("")
            with self.assertRaises(ValueError):
                find_video(video_index(root), "9")


class CsvIdsTest(unittest.TestCase):
    def _csv(self, text: str) -> Path:
        td = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, td, True)
        p = Path(td) / "v.csv"
        p.write_text(text, encoding="utf-8")
        return p

    def test_bom_is_stripped_and_other_columns_ignored(self):
        p = self._csv("\ufeffid,Video_file,Anno_file,Time,Country,Site,Orient,Calibration,Pov\n"
                      "101,x.mp4,a.xml,10:00,SE,A,N,c1,p1\n"
                      "102,,,,,,,,\n"
                      "101,dup.mp4,,,,,,,\n"
                      ",empty.mp4,,,,,,,\n")
        self.assertEqual(read_csv_ids(p), ["101", "102"])

    def test_csv_without_video_file_column_is_accepted(self):
        self.assertEqual(read_csv_ids(self._csv("id,Country\n7,SE\n")), ["7"])

    def test_csv_without_id_column_is_an_error_listing_the_columns(self):
        with self.assertRaisesRegex(SystemExit, "column 'id' is required.*Country"):
            read_csv_ids(self._csv("\ufeffVideo,Country\nx,SE\n"))


if __name__ == "__main__":
    unittest.main()
