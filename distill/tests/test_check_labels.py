from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import torch

from distill import check_labels
from distill.data import VeRiDataset, build_transform
from distill.tests.helpers import NUM_CLASSES, StubTeacher, make_fake_veri


class ColumnTeacher(torch.nn.Module):
    """StubTeacher with its logit columns picked / reordered: a teacher whose classifier rows do not line up with our labels."""

    def __init__(self, columns):
        super().__init__()
        self.base, self.columns = StubTeacher(), list(columns)
        self.num_classes = len(self.columns)

    def forward(self, x):
        feat, logits = self.base(x)
        return feat, logits[:, self.columns]


class AnalyseTests(unittest.TestCase):
    pids = {l: 1000 + l for l in range(10)}

    def test_aligned(self):
        labels = [l for l in range(10) for _ in range(3)]
        r = check_labels.analyse(labels, labels, [60.0] * 30, self.pids)
        self.assertEqual((r["identity"], r["classes"], r["accuracy"], r["shift"]), (10, 10, 1.0, None))
        self.assertEqual(r["histogram"], {0: 10})

    def test_missing_id_in_teacher_picks_the_least_confident_candidate(self):
        # teacher lacks our class 4: classes > 4 sit one row lower; class 4's images land on row 3 (arbitrary) with low confidence
        labels = [l for l in range(10) for _ in range(3)]
        preds = [l if l < 4 else (3 if l == 4 else l - 1) for l in labels]
        top = [20.0 if l == 4 else 60.0 for l in labels]
        r = check_labels.analyse(labels, preds, top, self.pids)
        self.assertEqual(r["shift"]["offset"], -1)
        self.assertEqual((r["shift"]["class_index"], r["shift"]["pid"]), (4, 1004))
        # same, but the missing class happens to land on its own row number (offset 0): still found
        preds2 = [l if l <= 4 else l - 1 for l in labels]
        r2 = check_labels.analyse(labels, preds2, top, self.pids)
        self.assertEqual(r2["shift"]["pid"], 1004)

    def test_report_truncates_the_histogram_to_the_ten_most_frequent_offsets(self):
        labels = [l for l in range(30) for _ in range(2)]
        preds = [l + (l % 15) for l in labels]  # 15 different offsets
        res = check_labels.analyse(labels, preds, [1.0] * 60, {l: l for l in range(30)})
        res.update(num_images=60, num_classes_ours=30, num_classes_teacher=60)
        line = [l for l in check_labels.report(res).splitlines() if "histogram" in l][0]
        self.assertIn("10 most frequent of 15 offsets", line)
        self.assertEqual(line.count(":") - 1, 10)  # label + 10 "offset: count" pairs

    def test_no_hypothesis_matches_prints_the_unusable_message(self):
        rng = np.random.default_rng(0)
        pids = [p for p in range(100, 200) for _ in range(4)]
        preds = rng.integers(0, 99, size=len(pids)).tolist()  # unrelated to any order
        best = check_labels.hypotheses(pids, preds)
        self.assertLess(best[0]["class_score"], 0.5)
        self.assertEqual(len(best), 3)
        labels = [p - 100 for p in pids]
        res = check_labels.analyse(labels, preds, [1.0] * len(pids), {l: l + 100 for l in range(100)})
        table = check_labels.class_table(pids, preds, [1.0] * len(pids))
        res.update(num_images=len(pids), num_classes_ours=100, num_classes_teacher=99, label_order="string", table=table, hypotheses=best,
                   purity={"mean": 0.2, "ge_half": 0, "distinct_rows": 60, "injective": False})
        text = check_labels.report(res)
        self.assertIn("does not match these identities at all", text)
        self.assertIn("distill.eval_veri --model teacher", text)
        self.assertIn("loss.weights.logit=0", text)
        self.assertNotIn("BEST HYPOTHESIS", text)

    def test_hypotheses_string_vs_numeric_hand_check(self):
        pids = [2, 10, 100, 33, 5, 7]
        string_rows = {10: 0, 100: 1, 2: 2, 33: 3, 5: 4, 7: 5}
        h = check_labels.hypotheses(pids, [string_rows[p] for p in pids], top=1)[0]
        self.assertEqual((h["order"], h["excluded_pid"], h["class_score"]), ("string", None, 1.0))
        numeric_rows = {2: 0, 5: 1, 7: 2, 10: 3, 33: 4, 100: 5}
        h = check_labels.hypotheses(pids, [numeric_rows[p] for p in pids], top=1)[0]
        self.assertEqual((h["order"], h["excluded_pid"], h["class_score"]), ("numeric", None, 1.0))

    def test_modal_row_ignores_a_stray_prediction(self):
        labels = [0, 0, 0, 1, 1, 1]
        r = check_labels.analyse(labels, [0, 0, 1, 1, 1, 1], [1.0] * 6, {0: 5, 1: 6})
        self.assertEqual(r["offsets"], {0: 0, 1: 0})
        self.assertAlmostEqual(r["accuracy"], 5 / 6)


class RunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls._tmp = cls.tmp
        cls.root = make_fake_veri(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _main(self, teacher, *extra):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = check_labels.main(["--data-root", str(self.root), "--n", "100", "--batch", "7", *extra], teacher=teacher)
        return code, buf.getvalue()

    def test_aligned_stub(self):
        code, out = self._main(StubTeacher())
        self.assertEqual(code, 0)
        self.assertIn(f"{NUM_CLASSES}/{NUM_CLASSES}", out)
        self.assertIn("top-1 accuracy: 1.000", out)
        self.assertNotIn("exclude_pids", out)

    def test_teacher_without_one_id_is_diagnosed(self):
        # labels are 0..5 (pid 2 is label 2); this teacher has 5 rows, none for pid 2 (its images land on a neighbour row)
        teacher = ColumnTeacher([0, 1, 3, 4, 5])
        ds = VeRiDataset(self.root, "train", build_transform(train=False))
        from distill.data import check_label_count

        with self.assertRaises(ValueError):
            check_label_count(ds, teacher.num_classes)
        res = check_labels.run(teacher, ds, n=100, batch=7)
        self.assertEqual(res["shift"]["pid"], 2)
        self.assertEqual(res["shift"]["offset"], -1)
        code, out = self._main(teacher)
        self.assertIn("class index 2 (pid 2): try exclude_pids: [2]", out)
        self.assertIn("classes: ours 6, teacher 5", out)
        self.assertEqual(code, 1)  # every class after the gap is shifted: accuracy 2/6 < 0.5, the script flags it
        # and the suggested fix aligns the labels
        code, out = self._main(teacher, "--exclude-pids", "2")
        self.assertIn("5/5", out)
        self.assertIn("top-1 accuracy: 1.000", out)

    def test_numeric_order_teacher_with_one_missing_pid_is_diagnosed(self):
        # pids in numeric order without 33: rows 2, 5, 7, 10, 100 -> our string labels 2, 4, 5, 0, 1 (33 has string label 3)
        teacher = ColumnTeacher([2, 4, 5, 0, 1])
        dump = Path(self._tmp.name) / "table.json"
        code, out = self._main(teacher, "--dump", str(dump))
        best = [l for l in out.splitlines() if l.startswith("  order=")][0]
        self.assertIn("order=numeric", best)
        self.assertIn("missing pid=33", best)
        self.assertIn("5/5", best)
        self.assertIn("--set data.label_order=numeric --set 'data.exclude_pids=[33]'", out)
        self.assertIn("--label-order numeric --exclude-pids 33", out)
        table = json.loads(dump.read_text())["table"]
        self.assertEqual([t["pid"] for t in table], [2, 5, 7, 10, 33, 100])
        self.assertEqual([t["modal_row"] for t in table][:3], [0, 1, 2])  # pids 2, 5, 7 -> rows 0, 1, 2
        # the printed flags, applied, align everything: accuracy 1.0, exit 0
        code, out = self._main(teacher, "--label-order", "numeric", "--exclude-pids", "33")
        self.assertEqual(code, 0)
        self.assertIn("top-1 accuracy: 1.000", out)
        self.assertIn("classes with purity >= 0.5: 5/5", out)
        self.assertIn("injective: True", out)

    def test_numeric_order_teacher_without_a_missing_pid(self):
        teacher = ColumnTeacher([2, 4, 5, 0, 3, 1])  # all six pids, numeric order
        code, out = self._main(teacher)
        self.assertIn("order=numeric", [l for l in out.splitlines() if l.startswith("  order=")][0])
        self.assertIn("--set data.label_order=numeric", out)
        self.assertNotIn("exclude_pids=[", out)
        code, out = self._main(teacher, "--label-order", "numeric")
        self.assertEqual(code, 0)
        self.assertIn("top-1 accuracy: 1.000", out)

    def test_dataset_missing_an_id_the_teacher_has(self):
        code, out = self._main(StubTeacher(), "--exclude-pids", "2")
        self.assertIn("extra row", out)
        self.assertNotIn("try exclude_pids", out)

    def test_wrong_label_map_exits_non_zero(self):
        code, out = self._main(ColumnTeacher(list(reversed(range(NUM_CLASSES)))))
        self.assertEqual(code, 1)
        self.assertIn("top-1 accuracy: 0.000", out)


if __name__ == "__main__":
    unittest.main()
