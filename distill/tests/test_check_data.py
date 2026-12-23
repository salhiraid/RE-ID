from __future__ import annotations

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from distill import check_data
from distill.tests.helpers import NUM_CLASSES, make_fake_veri


def run(root, *extra):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = check_data.main(["--data-root", str(root), "--n-decode", "1000", *extra])
    return code, buf.getvalue()


class CheckDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = make_fake_veri(Path(self.tmp.name) / "veri")

    def tearDown(self):
        self.tmp.cleanup()

    def test_clean_tree_report_and_outputs(self):
        out = Path(self.tmp.name) / "out"
        code, text = run(self.root, "--out", str(out))
        self.assertEqual(code, 0, text)
        res = json.loads((out / "check_data.json").read_text())
        self.assertEqual(res["errors"], [])
        tr = res["splits"]["train"]
        self.assertEqual((tr["jpg_files"], tr["parsed"], tr["junk_pid_minus1"], tr["ids"], tr["labels"]), (6 * 3 * 2 + 1, 36, 1, NUM_CLASSES, NUM_CLASSES))
        self.assertEqual(tr["per_id"], {"min": 6, "median": 6, "max": 6})
        self.assertEqual(tr["cameras"], {"c001": 12, "c002": 12, "c003": 12})
        self.assertEqual(tr["relabel_first5"][0], [10, 0])  # FastReID string order: veri_10 first
        self.assertEqual(tr["relabel_last5"][-1], [7, 5])
        self.assertEqual(res["splits"]["query"]["parsed"], 12)
        self.assertEqual(res["queries_without_valid_match"], [])
        for split in ("train", "query", "test"):
            d = res["splits"][split]["decode"]
            self.assertEqual(d["failed"], [])
            self.assertEqual(d["size_wh"]["min"], [40, 48])
        warn = " ".join(res["warnings"])
        self.assertIn("official VeRi-776 has 37778 / 576", warn)
        self.assertIn("teacher expects 575", warn)
        self.assertIn("exclude_pids", warn)
        self.assertIn("also in image_train", warn)  # the fake query pids reuse train pids
        for name in ("samples_train.jpg", "samples_eval.jpg", "report.md"):
            self.assertTrue((out / name).is_file(), name)
        for name in ("samples_train.jpg", "samples_eval.jpg"):  # 4 rows of 4 tiles (train; eval: query + 3 matches)
            with Image.open(out / name) as im:
                self.assertEqual(im.size, (4 * 160, 4 * 174))
        self.assertIn("relabel", (out / "report.md").read_text())

    def test_exclude_pids_changes_the_label_count(self):
        code, text = run(self.root, "--exclude-pids", "2", "7")
        self.assertEqual(code, 0)
        self.assertIn("train labels after exclude_pids: 4", text)

    def test_missing_folder_is_an_error(self):
        shutil.rmtree(self.root / "image_query")
        code, text = run(self.root)
        self.assertEqual(code, 1)
        self.assertIn("image_query: folder not found", text)

    def test_empty_folder_and_bad_names_are_errors(self):
        for f in (self.root / "image_query").glob("*.jpg"):
            f.unlink()
        code, text = run(self.root)
        self.assertEqual(code, 1)
        self.assertIn("image_query: no usable image", text)
        shutil.copy(self.root / "image_train" / "0002_c001_00001000_0.jpg", self.root / "image_train" / "not_a_veri_name.jpg")
        code, text = run(self.root)
        self.assertIn("1 file names do not match", text)
        self.assertIn("not_a_veri_name.jpg", text)

    def test_corrupt_jpg_is_listed_and_fails(self):
        bad = self.root / "image_train" / "0002_c001_00001000_0.jpg"
        bad.write_bytes(bad.read_bytes()[:50])  # truncated
        (self.root / "image_test" / "0005_c002_00002000_0.jpg").write_bytes(b"not a jpeg at all")
        out = Path(self.tmp.name) / "out"
        code, text = run(self.root, "--out", str(out))
        self.assertEqual(code, 1)
        res = json.loads((out / "check_data.json").read_text())
        self.assertEqual([f["file"] for f in res["splits"]["train"]["decode"]["failed"]], [bad.name])
        self.assertEqual([f["file"] for f in res["splits"]["test"]["decode"]["failed"]], ["0005_c002_00002000_0.jpg"])
        self.assertIn("unreadable", text)

    def test_query_without_a_valid_gallery_match_is_an_error(self):
        for f in (self.root / "image_test").glob("0900_c00[23]_*.jpg"):  # pid 900 is left with camera 1 only
            f.unlink()
        code, text = run(self.root)
        self.assertEqual(code, 1)
        self.assertIn("1 query images have no valid gallery match", text)
        self.assertIn("0900_c001_", text)

    def test_warnings_alone_do_not_fail(self):
        shutil.copy(self.root / "image_train" / "0002_c001_00001000_0.jpg", self.root / "image_test" / "0002_c001_00001000_0.jpg")  # duplicate name
        code, text = run(self.root)
        self.assertEqual(code, 0)
        self.assertIn("file names occur in more than one split", text)

    def test_query_images_inside_the_test_set_are_expected_not_a_warning(self):
        for f in (self.root / "image_train").glob("*.jpg"):  # the fake tree reuses names across splits: keep only query / test overlap
            if (self.root / "image_query" / f.name).exists() or (self.root / "image_test" / f.name).exists():
                f.unlink()
        for f in (self.root / "image_query").glob("*.jpg"):  # VeRi-776: the query set is a subset of the test set
            if not (self.root / "image_test" / f.name).exists():
                shutil.copy(f, self.root / "image_test" / f.name)
        code, text = run(self.root)
        self.assertEqual(code, 0)
        self.assertIn("query images are also in image_test", text)
        self.assertNotIn("file names occur in more than one split", text)

    def test_junk_and_scan(self):
        sc = check_data.scan(self.root / "image_train")
        self.assertEqual((sc["files"], len(sc["items"]), sc["junk"], sc["bad"]), (37, 36, 1, []))
        m = check_data.valid_matches([(Path("q"), 5, 0), (Path("q"), 5, 1)], [(Path("g"), 5, 0), (Path("g"), 6, 1)])
        self.assertEqual(m, [[], [0]])


if __name__ == "__main__":
    unittest.main()
