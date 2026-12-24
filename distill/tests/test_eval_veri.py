from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from distill import eval_veri
from distill.data import VeRiDataset, build_transform
from distill.models import build_student, save_student
from distill.tests.helpers import make_fake_veri


class EvaluateTests(unittest.TestCase):
    # gallery: (pid, cam) = g0 (1,1) g1 (2,1) g2 (1,2) g3 (3,2) g4 (1,3) g5 (2,2)
    g_pids, g_cams = [1, 2, 1, 3, 1, 2], [1, 1, 2, 2, 3, 2]
    q_pids, q_cams = [1, 2, 9], [1, 3, 1]
    dist = np.array([
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],  # q0: g0 is the same pid + same cam -> removed
        [0.2, 0.0, 0.3, 0.4, 0.5, 0.1],  # q1: hits g1, g5 first
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],  # q2: pid 9 not in the gallery -> skipped
    ])

    def test_hand_checked_map_and_cmc_with_same_pid_same_cam_removal(self):
        r = eval_veri.evaluate(self.dist, self.q_pids, self.g_pids, self.q_cams, self.g_cams)
        # q0 after removal: [g1 no, g2 yes, g3 no, g4 yes, g5 no] -> AP = (1/2 + 2/4) / 2 = 0.5, first hit at rank 2
        # q1: [g1 yes, g5 yes, g0, g2, g3, g4 no]               -> AP = 1.0, first hit at rank 1
        self.assertAlmostEqual(r["mAP"], 0.75)
        self.assertEqual(r["CMC"], {1: 0.5, 5: 1.0, 10: 1.0})
        self.assertEqual((r["num_valid_queries"], r["num_queries"]), (2, 3))

    def test_removal_matters(self):
        # same query without the removal (pretend a different camera): g0 is a rank-1 hit, AP = (1 + 2/3 + 3/5) / 3
        r = eval_veri.evaluate(self.dist[:1], [1], self.g_pids, [7], self.g_cams)
        self.assertAlmostEqual(r["mAP"], (1 + 2 / 3 + 3 / 5) / 3)
        self.assertEqual(r["CMC"][1], 1.0)
        same = eval_veri.evaluate(self.dist[:1], [1], self.g_pids, [1], self.g_cams)
        self.assertAlmostEqual(same["mAP"], 0.5)
        self.assertEqual(same["CMC"][1], 0.0)

    def test_same_pid_other_camera_and_other_pid_same_camera_are_kept(self):
        # q: pid 1 cam 1. g0 pid 1 cam 2 (hit, kept), g1 pid 2 cam 1 (negative, kept: only same pid AND cam is removed)
        r = eval_veri.evaluate([[0.2, 0.1]], [1], [1, 2], [1], [2, 1])
        self.assertEqual(r["CMC"][1], 0.0)
        self.assertAlmostEqual(r["mAP"], 0.5)

    def test_all_queries_invalid_raises(self):
        with self.assertRaises(ValueError):
            eval_veri.evaluate([[0.1]], [1], [1], [1], [1])  # the only match is removed

    def test_cmc_pads_when_gallery_shorter_than_rank(self):
        r = eval_veri.evaluate([[0.1, 0.2]], [1], [2, 1], [1], [1, 2], ranks=(1, 10))
        self.assertEqual(r["CMC"], {1: 0.0, 10: 1.0})

    def test_distance_matrix_is_cosine(self):
        d = eval_veri.distance_matrix(np.array([[1.0, 0.0], [0.0, 3.0]]), np.array([[2.0, 0.0], [1.0, 1.0]]))
        np.testing.assert_allclose(d, [[0.0, 1 - 2 ** -0.5], [1.0, 1 - 2 ** -0.5]], atol=1e-6)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = make_fake_veri(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_extract_features_flip_and_order(self):
        ds = VeRiDataset(self.root, "query", build_transform(train=False))
        edge = lambda x: x[:, :, :, :1].mean(dim=(2, 3))  # noqa: E731  asymmetric: the left-most column only
        left = np.stack([ds[i][0][:, :, 0].mean(1).numpy() for i in range(len(ds))])
        right = np.stack([ds[i][0][:, :, -1].mean(1).numpy() for i in range(len(ds))])
        plain = eval_veri.extract_features(edge, ds, batch=5)  # 12 images, batches 5 + 5 + 2: order must be kept
        np.testing.assert_allclose(plain, left, rtol=1e-5)
        flipped = eval_veri.extract_features(edge, ds, batch=5, flip=True)
        np.testing.assert_allclose(flipped, (left + right) / 2, rtol=1e-5)
        self.assertGreater(float(np.abs(flipped - plain).max()), 1e-3)  # the fake images are noisy: the two edges differ

    def test_subset_hand_checked(self):
        tf = build_transform(train=False)
        q, g = VeRiDataset(self.root, "query", tf), VeRiDataset(self.root, "test", tf)  # 12 queries (pids 2, 5, 7, 900 x cams 1-3), 24 gallery images
        same = eval_veri.subset(q, g)
        self.assertTrue(same[0] is q and same[1] is g)  # nothing asked: unchanged
        a, b = eval_veri.subset(q, g, 4)  # evenly spaced queries 0, 4, 7, 11: pids 2, 5, 7, 900; every gallery image of those pids
        self.assertEqual((a.pids, len(b)), ([2, 5, 7, 900], 24))
        a, b = eval_veri.subset(q, g, 2)  # queries 0 and 11: pids 2 and 900 -> only their 6 + 6 gallery images
        self.assertEqual((a.pids, sorted(b.pids)), ([2, 900], [2] * 6 + [900] * 6))
        self.assertTrue(set(b.paths) <= set(g.paths))
        _, b = eval_veri.subset(q, g, 2, 5)  # cut to 5 evenly spaced of those 12
        self.assertEqual((len(b), sorted(b.pids)), (5, [2, 2, 900, 900, 900]))
        _, b = eval_veri.subset(q, g, 2, 40)  # topped up with the other pids as distractors: the whole gallery
        self.assertEqual((len(b), sorted(set(b.pids))), (24, [2, 5, 7, 900]))
        a, b = eval_veri.subset(q, g, None, 7)
        self.assertEqual((len(a), len(b)), (12, 7))
        r = eval_veri.run(lambda x: x.mean(dim=(2, 3)), self.root, batch=4, max_query=2)
        self.assertEqual((r["num_queries"], r["num_images"]), (2, 2 + 12))
        self.assertGreater(r["mAP"], 0.99)
        self.assertEqual(eval_veri.run(lambda x: x.mean(dim=(2, 3)), self.root, batch=4)["num_images"], 12 + 24)

    def test_cli_teacher_with_stub(self):
        from unittest import mock

        from distill.tests.helpers import StubTeacher

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "t.json"
            with mock.patch("distill.teacher.build_teacher", return_value=StubTeacher()) as build, contextlib.redirect_stdout(io.StringIO()):
                r = eval_veri.main(["--model", "teacher", "--data-root", str(self.root), "--batch", "5", "--device", "cpu", "--out", str(out)])
            build.assert_called_once_with(device="cpu")
            saved = json.loads(out.read_text())
            self.assertEqual((saved["model"], saved["num_queries"]), ("teacher", 12))
            self.assertAlmostEqual(saved["mAP"], r["mAP"])
            self.assertGreater(r["mAP"], 0.9)  # the stub feature is a linear map of the per-pid colour

    def test_run_end_to_end_with_colour_feature(self):
        r = eval_veri.run(lambda x: x.mean(dim=(2, 3)), self.root, batch=4)
        self.assertEqual(r["num_queries"], 12)  # 4 pids x 3 cams (one image each)
        self.assertGreater(r["mAP"], 0.99)  # solid colour per pid: perfect ranking
        self.assertEqual(r["CMC"][1], 1.0)

    def test_cli_student_checkpoint_writes_json(self):
        student = build_student({"backbone": "osnet_x0_25", "student_input": [64, 64], "num_classes": 6})
        with tempfile.TemporaryDirectory() as td:
            ckpt, out = Path(td) / "s.pth", Path(td) / "r.json"
            save_student(ckpt, student, epoch=3)
            with contextlib.redirect_stdout(io.StringIO()):
                r = eval_veri.main(["--model", "student", "--checkpoint", str(ckpt), "--data-root", str(self.root), "--batch", "8", "--flip-test", "--out", str(out)])
            saved = json.loads(out.read_text())
            self.assertEqual(saved["model"], "student")
            self.assertEqual(set(saved["CMC"]), {"1", "5", "10"})
            self.assertAlmostEqual(saved["mAP"], r["mAP"])
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                eval_veri.main(["--model", "student", "--data-root", str(self.root)])  # no --checkpoint


if __name__ == "__main__":
    unittest.main()
