"""Embedding-size study: students with a 128 / 256-d deployed feature distilled from the 2048-d teacher, and the comparison table."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import torch

from distill import compare, eval_veri, losses, models, train
from distill.tests.helpers import StubTeacher, make_fake_veri
from distill.tests.test_train import CONFIGS, tiny

TEACHER_DIM = 2048


def _cfg(backbone="osnet_x0_25", **kw):
    return {"backbone": backbone, "student_input": [64, 32], "num_classes": 10, "teacher_dim": TEACHER_DIM, **kw}


class EmbedDimModelTests(unittest.TestCase):
    def test_forward_shapes_and_encode_dim(self):
        x = torch.rand(3, 3, 256, 256) * 255
        for backbone, width in (("osnet_x0_5", 256), ("resnet18", 512)):
            for dim in (128, 256):
                with self.subTest(backbone=backbone, embed_dim=dim):
                    m = models.build_student(_cfg(backbone, embed_dim=dim)).eval()
                    self.assertEqual((m.feat_dim, m.backbone_dim), (dim, width))
                    out = m(x)
                    self.assertEqual(out["feat"].shape, (3, dim))
                    self.assertEqual(out["logits"].shape, (3, 10))
                    self.assertEqual(out["proj"].shape, (3, TEACHER_DIM))
                    self.assertEqual(m.encode(x).shape, (3, dim))
                    self.assertEqual(m.classifier.in_features, dim)
                    self.assertEqual((m.projector.in_features, m.projector.out_features), (dim, TEACHER_DIM))
                    self.assertEqual(m.neck.num_features, dim)
                    self.assertFalse(m.neck.bias.requires_grad)
                    # the embedding layer exists only when it changes the width
                    self.assertEqual(isinstance(m.embed, torch.nn.Linear), dim != width)

    def test_default_is_the_backbone_width_and_equal_dim_adds_no_layer(self):
        m = models.build_student(_cfg())
        self.assertEqual(m.feat_dim, 128)
        self.assertIsNone(m.student_config["embed_dim"])
        same = models.build_student(_cfg(embed_dim=128))
        self.assertEqual(models.count_params(same), models.count_params(m))  # nothing extra for embed_dim == C

    def test_deploy_params_include_the_embedding_layer_and_exclude_the_heads(self):
        base = models.count_params(models.build_student(_cfg("resnet18")))
        for dim in (128, 256):
            m = models.build_student(_cfg("resnet18", embed_dim=dim))
            p = models.count_params(m)
            extra_embed = 512 * dim
            neck_delta = 2 * dim - 2 * 512  # BN weight + bias (running stats are buffers, not parameters)
            self.assertEqual(p["deploy"], base["deploy"] + extra_embed + neck_delta)
            self.assertEqual(p["deploy"], sum(q.numel() for mod in (m.backbone, m.embed, m.neck) for q in mod.parameters()))
            heads = sum(q.numel() for mod in (m.classifier, m.projector) for q in mod.parameters())
            self.assertEqual(p["total"], p["deploy"] + heads)

    def test_validation(self):
        for bad, text in ((300, "above the maximum of 256"), (257, "above the maximum"), (0, "null or an integer >= 1"), (-5, "null or an integer"),
                          (True, "null or an integer"), (128.0, "null or an integer"), ("128", "null or an integer")):
            with self.subTest(embed_dim=bad), self.assertRaises(ValueError) as ctx:
                models.build_student(_cfg(embed_dim=bad))
            self.assertIn(text, str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            models.build_student(_cfg(embed_dim=300))
        self.assertIn("allow_large_embed", str(ctx.exception))
        big = models.build_student(_cfg(embed_dim=300, allow_large_embed=True))
        self.assertEqual(big.encode(torch.rand(2, 3, 64, 32) * 255).shape, (2, 300))
        models.build_student(_cfg(embed_dim=256))  # the maximum itself is fine
        models.build_student(_cfg(embed_dim=1))

    def test_embed_dim_above_the_backbone_width_warns_rank_deficient(self):
        with self.assertLogs("distill.models", level="WARNING") as logs:
            models.build_student(_cfg("osnet_x0_25", embed_dim=256))  # x0.25 is 128 wide
        self.assertIn("rank is at most 128", logs.output[0])
        with self.assertNoLogs("distill.models", level="WARNING"):
            models.build_student(_cfg("osnet_x0_25", embed_dim=128))  # native width
            models.build_student(_cfg("osnet_x0_5", embed_dim=128))  # a real reduction

    def test_checkpoint_round_trip_keeps_embed_dim(self):
        x = torch.rand(3, 3, 256, 256) * 255
        for dim in (128, 256):
            m = models.build_student(_cfg("resnet18", embed_dim=dim))
            m.train()(torch.rand(4, 3, 64, 32) * 255)
            m.eval()
            with tempfile.TemporaryDirectory() as td:
                models.save_student(Path(td) / "s.pth", m, epoch=2)
                loaded, ckpt = models.load_student(Path(td) / "s.pth")
            self.assertEqual(ckpt["student_config"]["embed_dim"], dim)
            self.assertEqual(loaded.feat_dim, dim)
            with torch.no_grad():
                self.assertTrue(torch.equal(m.encode(x), loaded.encode(x)))

    def test_old_checkpoint_without_embed_dim_still_loads(self):
        m = models.build_student(_cfg()).eval()
        with tempfile.TemporaryDirectory() as td:
            models.save_student(Path(td) / "s.pth", m)
            ckpt = torch.load(Path(td) / "s.pth", weights_only=True)
            for key in ("embed_dim", "allow_large_embed"):
                del ckpt["student_config"][key]  # as written before the embedding size existed
            torch.save(ckpt, Path(td) / "old.pth")
            loaded, _ = models.load_student(Path(td) / "old.pth")
        self.assertEqual(loaded.feat_dim, 128)
        self.assertIsNone(loaded.student_config["embed_dim"])


class DifferentDimensionLossTests(unittest.TestCase):
    """The student feature (128 / 256) and the teacher feature (2048) never meet directly."""

    def test_embedding_loss_goes_through_the_projector(self):
        for dim in (128, 256):
            m = models.build_student(_cfg("osnet_x0_5", embed_dim=dim))
            out = m(torch.rand(4, 3, 64, 32) * 255)
            t_feat = torch.randn(4, TEACHER_DIM)
            self.assertEqual((out["feat"].shape[1], t_feat.shape[1]), (dim, TEACHER_DIM))
            with self.assertRaises(RuntimeError):  # comparing feat and t_feat directly is impossible
                losses.embed_loss(out["feat"], t_feat)
            loss = losses.embed_loss(out["proj"], t_feat)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(float(m.projector.weight.grad.abs().sum()), 0)

    def test_relation_loss_needs_no_equal_dims_and_is_the_batch_similarity_match(self):
        for dim in (128, 256):
            feat = torch.randn(6, dim, requires_grad=True)
            t_feat = torch.randn(6, TEACHER_DIM)
            for kind in ("kl", "mse"):
                loss = losses.relation_loss(feat, t_feat, kind)
                self.assertTrue(torch.isfinite(loss))
            losses.relation_loss(feat, t_feat).backward()
            self.assertGreater(float(feat.grad.abs().sum()), 0)
        # equal similarity structure in different dimensions gives zero: the same unit vectors padded with zeros, 2 -> 5 dims
        base = torch.randn(5, 2)
        self.assertAlmostEqual(float(losses.relation_loss(base, torch.cat([base, torch.zeros(5, 3)], 1))), 0.0, places=5)
        self.assertAlmostEqual(float(losses.relation_loss(base, torch.cat([base, torch.zeros(5, 3)], 1), "mse")), 0.0, places=6)

    def test_full_distill_loss_with_real_student_and_2048_teacher(self):
        teacher = StubTeacher(feat_dim=TEACHER_DIM, num_classes=10)
        crit = losses.DistillLoss({"weights": {"embed": 1, "relation": 1, "logit": 0.5, "id": 0.5, "triplet": 0.5}})
        x = torch.rand(8, 3, 64, 32) * 255
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        for dim in (128, 256):
            m = models.build_student(_cfg("osnet_x0_5", embed_dim=dim, cls_scale=64))
            t_feat, t_logits = teacher(x)
            total, parts = crit(m(x), labels, t_feat, t_logits)
            total.backward()
            self.assertEqual(set(parts), {"embed", "relation", "logit", "id", "triplet", "total"})
            self.assertTrue(torch.isfinite(total))
            names = ("neck.weight", "classifier.weight", "projector.weight") + (("embed.weight",) if dim != 256 else ())  # osnet_x0_5 is 256 wide
            for name in names:
                self.assertGreater(float(dict(m.named_parameters())[name].grad.abs().sum()), 0, name)


class CompareTests(unittest.TestCase):
    @staticmethod
    def _metrics(id_, backbone, dim, mAP, finished=True):
        best = {"mAP": mAP, "rank1": mAP + 0.1, "rank5": mAP + 0.2, "rank10": mAP + 0.25, "epoch": 10} if mAP is not None else None
        return {"id": id_, "student": {"backbone": backbone}, "input_size": [256, 128], "feat_dim": dim, "embed_dim": dim, "epochs_done": 10 if finished else 4,
                "epochs": 10, "finished": finished, "params": {"total": 2_500_000, "deploy": 1_234_567}, "best": best}

    def test_table_from_fake_metrics_and_teacher_row(self):
        with tempfile.TemporaryDirectory() as td:
            for m in (self._metrics("resnet18_e256", "resnet18", 256, 0.6), self._metrics("resnet18_e128", "resnet18", 128, 0.5),
                      self._metrics("osnet_x0_5_e128", "osnet_x0_5", 128, None, finished=False)):
                (Path(td) / m["id"]).mkdir()
                (Path(td) / m["id"] / "metrics.json").write_text(json.dumps(m))
            (Path(td) / "empty_run").mkdir()  # a folder without metrics.json is ignored
            teacher = {"mAP": 0.8, "CMC": {"1": 0.95, "5": 0.97, "10": 0.98}, "model": "teacher"}
            (Path(td) / "teacher_reference.json").write_text(json.dumps(teacher))
            md = Path(td) / "out.md"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                text = compare.main(["--experiments", td, "--md", md.as_posix()])
            self.assertEqual(md.read_text(), text)
            self.assertEqual(buf.getvalue(), text)
            lines = text.splitlines()
            self.assertEqual(lines[0], "| " + " | ".join(compare.HEADER) + " |")
            self.assertEqual(len(lines), 2 + 4)  # header, rule, teacher + 3 students
            self.assertTrue(lines[2].startswith("| teacher | FastReID SBS R50-ibn | 2048 | 256x256 | - | - | 80.00 | 95.00 | 97.00 | 98.00 |"))
            # sorted by backbone, then embed_dim
            self.assertEqual([l.split(" | ")[0].lstrip("| ") for l in lines[3:]], ["osnet_x0_5_e128", "resnet18_e128", "resnet18_e256"])
            self.assertIn("| osnet_x0_5_e128 | osnet_x0_5 | 128 | 256x128 | 2.50 | 1.23 | - | - | - | - | 4/10 (unfinished) |", lines[3])
            self.assertIn("| resnet18_e256 | resnet18 | 256 | 256x128 | 2.50 | 1.23 | 60.00 | 70.00 | 80.00 | 85.00 | 10/10 |", lines[5])
            # without the teacher file there is no teacher row
            (Path(td) / "teacher_reference.json").unlink()
            self.assertEqual(len(compare.table(td).splitlines()), 2 + 3)

    def test_no_experiments_is_a_clear_error(self):
        with tempfile.TemporaryDirectory() as td, self.assertRaises(SystemExit) as ctx:
            compare.table(td)
        self.assertIn("metrics.json", str(ctx.exception))


class TwoStudentsSmokeTests(unittest.TestCase):
    def test_two_embed_dims_train_side_by_side_and_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fake_veri(Path(tmp) / "veri")
            out_dir = Path(tmp) / "exp"
            teacher = StubTeacher(feat_dim=TEACHER_DIM)  # different from both student dims
            for dim in (128, 256):
                cfg = tiny(tmp, root, "resnet18_e128", **{"id": f"resnet18_e{dim}", "student.embed_dim": dim, "train.epochs": 1,
                                                          "train.warmup_epochs": 0})
                m = train.run(cfg, teacher=teacher)
                self.assertEqual((m["embed_dim"], m["feat_dim"], m["teacher_dim"]), (dim, dim, TEACHER_DIM))
                self.assertEqual(m["student"]["embed_dim"], dim)
                self.assertTrue((out_dir / f"resnet18_e{dim}" / "best.pth").is_file())
            # eval_veri on both checkpoints, then the table
            with contextlib.redirect_stdout(io.StringIO()):
                for dim in (128, 256):
                    r = eval_veri.main(["--model", "student", "--checkpoint", str(out_dir / f"resnet18_e{dim}" / "best.pth"), "--data-root", str(root),
                                        "--batch", "8"])
                    self.assertGreaterEqual(r["mAP"], 0)
                eval_veri.main(["--model", "student", "--checkpoint", str(out_dir / "resnet18_e128" / "best.pth"), "--data-root", str(root),
                                "--out", str(out_dir / "teacher_reference.json")])  # any eval json works as the reference row here
            text = compare.table(out_dir)
            self.assertEqual(len(text.splitlines()), 2 + 1 + 2)
            self.assertIn("| resnet18_e128 | resnet18 | 128 |", text)
            self.assertIn("| resnet18_e256 | resnet18 | 256 |", text)
            self.assertIn("embed 256", (Path(tmp) / "LOG.md").read_text())

    def test_train_refuses_embed_dim_above_the_cap(self):
        with self.assertRaises(SystemExit) as ctx:
            train.load_config(CONFIGS / "resnet18_e256.yaml", {"student.embed_dim": 512})
        self.assertIn("allow_large_embed", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
