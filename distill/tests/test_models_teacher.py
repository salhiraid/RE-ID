from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from distill import data, models
from distill.tests.helpers import NUM_CLASSES, StubTeacher, make_fake_veri

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = Path(os.environ.get("REID_WEIGHTS") or ROOT / "models" / "veri_sbs_R50-ibn.pth")
REPO = Path(os.environ.get("REID_REPO") or ROOT / "external" / "fast-reid")


def _cfg(backbone, **kw):
    return {"backbone": backbone, "student_input": [64, 32], "num_classes": 10, "teacher_dim": 2048, **kw}


class StudentTests(unittest.TestCase):
    def test_build_and_forward_shapes(self):
        x = torch.rand(3, 3, 256, 256) * 255
        for cfg, dim in ((_cfg("osnet_x0_25"), 128), (_cfg("resnet18"), 512), (_cfg("resnet18", source="torchvision"), 512),
                         (_cfg("mobilenetv3_large_100"), 960)):
            with self.subTest(cfg=cfg):
                m = models.build_student(cfg)
                out = m(x)
                self.assertEqual(m.feat_dim, dim)
                self.assertEqual(tuple(out["feat"].shape), (3, dim))
                self.assertEqual(tuple(out["logits"].shape), (3, 10))
                self.assertEqual(tuple(out["proj"].shape), (3, 2048))
                self.assertTrue(all(torch.isfinite(v).all() for v in out.values()))
                self.assertEqual(set(m(x, train=False)), {"feat"})
                self.assertFalse(m.neck.bias.requires_grad)

    def test_input_is_normalised_then_interpolated_to_student_input(self):
        m = models.build_student(_cfg("osnet_x0_25"))
        seen = []
        m.backbone.register_forward_pre_hook(lambda mod, args: seen.append(args[0].detach().clone()))
        mean = torch.tensor(models.IMAGENET_MEAN).view(1, 3, 1, 1) * 255
        m.eval()
        m.encode(mean.expand(2, 3, 256, 256).contiguous())  # a constant mean-colour image -> zeros after normalisation
        self.assertEqual(tuple(seen[-1].shape), (2, 3, 64, 32))
        self.assertLess(float(seen[-1].abs().max()), 1e-4)
        m.encode(torch.rand(2, 3, 64, 32) * 255)  # already the student size: no resampling
        self.assertEqual(tuple(seen[-1].shape), (2, 3, 64, 32))

    def test_interpolation_is_bicubic_antialias(self):
        m = models.build_student(_cfg("osnet_x0_25")).eval()
        seen = []
        m.backbone.register_forward_pre_hook(lambda mod, args: seen.append(args[0].detach().clone()))
        x = torch.rand(1, 3, 256, 256) * 255
        m.encode(x)
        norm = (x - m.mean) / m.std
        ref = torch.nn.functional.interpolate(norm, size=(64, 32), mode="bicubic", antialias=True, align_corners=False)
        self.assertTrue(torch.allclose(seen[0], ref, atol=1e-5))

    def test_encode_is_eval_feature_and_deterministic(self):
        m = models.build_student(_cfg("osnet_x0_25")).eval()
        x = torch.rand(2, 3, 256, 256) * 255
        with torch.no_grad():
            self.assertTrue(torch.equal(m.encode(x), m(x)["feat"]))
            self.assertTrue(torch.equal(m.encode(x), m.encode(x)))

    def test_cosine_classifier_option_bounded_by_scale(self):
        m = models.build_student(_cfg("osnet_x0_25", cls_scale=16.0)).eval()
        logits = m(torch.rand(2, 3, 256, 256) * 255)["logits"]
        self.assertLessEqual(float(logits.abs().max()), 16.0 + 1e-4)

    def test_gradients_reach_backbone_and_heads(self):
        m = models.build_student(_cfg("osnet_x0_25"))
        out = m(torch.rand(4, 3, 256, 256) * 255)
        (out["logits"].sum() + out["proj"].sum()).backward()
        self.assertGreater(float(m.backbone.net.conv1.conv.weight.grad.abs().sum()), 0)
        self.assertIsNotNone(m.classifier.weight.grad)
        self.assertIsNotNone(m.projector.weight.grad)
        self.assertIsNone(m.neck.bias.grad)

    def test_count_params(self):
        m = models.build_student(_cfg("osnet_x0_25"))
        c = models.count_params(m)
        self.assertGreater(c["total"], c["deploy"])
        self.assertEqual(c["total"] - c["deploy"], sum(p.numel() for p in [*m.classifier.parameters(), *m.projector.parameters()]))

    def test_osnet_drops_unused_fc_and_classifier(self):
        for name, width in (("osnet_x0_25", 128), ("osnet_x0_5", 256)):
            m = models.build_student(_cfg(name))
            self.assertEqual(m.feat_dim, width)  # conv5 width, not torchreid's 512-d fc
            keys = [k for k in m.state_dict() if k.startswith("backbone.net.fc") or k.startswith("backbone.net.classifier")]
            self.assertEqual(keys, [])
            self.assertEqual(models.count_params(m)["deploy"], sum(p.numel() for p in [*m.backbone.parameters(), *m.neck.parameters()]))
            self.assertEqual(sum(p.numel() for n, p in m.named_parameters() if n.startswith("backbone.")), sum(p.numel() for p in m.backbone.parameters()))
        self.assertEqual(models.build_student(_cfg("osnet_x0_25"))(torch.rand(2, 3, 64, 32) * 255)["feat"].shape, (2, 128))

    def test_save_converts_numpy_values_to_plain_types(self):
        m = models.build_student(_cfg("osnet_x0_25", num_classes=np.int64(10)))
        m.student_config["student_input"] = (np.int64(64), np.int64(32))
        metrics = {"mAP": np.float32(0.5), "rank1": np.float64(0.25), "n": np.int64(3), "curve": np.array([0.1, 0.2]), "CMC": {1: np.float32(0.75)}}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "s.pth"
            models.save_student(path, m, epoch=np.int64(2), metrics=metrics)  # would fail to load with weights_only=True otherwise
            loaded, ckpt = models.load_student(path)
            self.assertEqual(ckpt["epoch"], 2)
            self.assertEqual(ckpt["metrics"]["mAP"], 0.5)
            self.assertEqual(ckpt["metrics"]["curve"], [0.1, 0.2])
            self.assertEqual(ckpt["metrics"]["CMC"], {"1": 0.75})
            self.assertEqual(ckpt["student_config"]["student_input"], [64, 32])
            self.assertEqual(type(ckpt["student_config"]["num_classes"]), int)
            self.assertEqual(loaded.student_config["num_classes"], 10)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            models.build_student({"backbone": "osnet_x0_25", "nonsense": 1})
        with self.assertRaises(ValueError):
            models.build_student({"backbone": "resnet18", "source": "caffe"})

    def test_save_load_round_trip(self):
        m = models.build_student(_cfg("osnet_x0_25"))
        m.train()
        m(torch.rand(4, 3, 256, 256) * 255)  # moves the BN running statistics away from their init
        m.eval()
        x = torch.rand(3, 3, 256, 256) * 255
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "s.pth"
            models.save_student(path, m, epoch=5, metrics={"mAP": 0.5})
            loaded, ckpt = models.load_student(path)
            self.assertEqual((ckpt["epoch"], ckpt["metrics"]), (5, {"mAP": 0.5}))
            self.assertEqual(ckpt["student_config"], m.student_config)
            self.assertFalse(loaded.training)
            with torch.no_grad():
                self.assertTrue(torch.equal(m.encode(x), loaded.encode(x)))
                self.assertTrue(torch.equal(m(x)["logits"], loaded(x)["logits"]))
            torch.save({"state_dict": {}}, path)
            with self.assertRaises(ValueError):
                models.load_student(path)

    def test_load_forces_pretrained_off(self):
        m = models.build_student(_cfg("osnet_x0_25"))
        m.student_config["pretrained"] = True  # as if trained from ImageNet weights
        with tempfile.TemporaryDirectory() as td:
            models.save_student(Path(td) / "s.pth", m)
            loaded, _ = models.load_student(Path(td) / "s.pth")  # must not try to download
            self.assertFalse(loaded.student_config["pretrained"])


class TeacherEnvMessageTests(unittest.TestCase):
    """The command line tools name the three environment variables instead of a bare RuntimeError."""

    def test_missing_env_is_a_clear_exit(self):
        import contextlib
        import io
        from unittest import mock

        from distill import check_labels, eval_veri

        env = {"REID_WEIGHTS": "", "REID_REPO": "", "REID_DEVICE": ""}
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, env):
            root = make_fake_veri(Path(td) / "veri")
            for call in (lambda: check_labels.main(["--data-root", str(root)]),
                         lambda: eval_veri.main(["--model", "teacher", "--data-root", str(root)])):
                with self.assertRaises(SystemExit) as ctx, contextlib.redirect_stdout(io.StringIO()):
                    call()
                msg = str(ctx.exception)
                for name in ("REID_WEIGHTS", "REID_REPO", "REID_DEVICE"):
                    self.assertIn(name, msg)
            with mock.patch.dict(os.environ, {"REID_WEIGHTS": "/nonexistent.pth", "REID_REPO": "/nonexistent"}), self.assertRaises(SystemExit) as ctx:
                from distill.teacher import build_teacher_cli

                build_teacher_cli()
            self.assertIn("/nonexistent.pth", str(ctx.exception))


class TeacherCliOutOfMemoryTest(unittest.TestCase):
    def test_oom_message_points_at_the_gpu_not_the_environment(self):
        from unittest import mock

        from distill import teacher as T

        with mock.patch.object(T, "build_teacher", side_effect=RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")), \
                self.assertRaises(SystemExit) as ctx:
            T.build_teacher_cli("cuda")
        msg = str(ctx.exception)
        self.assertIn("CUDA_VISIBLE_DEVICES", msg)
        self.assertNotIn("REID_WEIGHTS", msg)


class StubTeacherIdSanityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = make_fake_veri(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_id_sanity_on_stub(self):
        from distill.teacher import id_sanity

        ds = data.VeRiDataset(self.root, "train", data.build_transform(train=False))
        self.assertEqual(id_sanity(StubTeacher(), ds, n=100, batch=7), 1.0)
        ds.labels = [(l + 1) % NUM_CLASSES for l in ds.labels]  # a wrong label map is caught
        self.assertEqual(id_sanity(StubTeacher(), ds, n=100), 0.0)

    def test_id_sanity_subsamples(self):
        from distill.teacher import id_sanity

        ds = data.VeRiDataset(self.root, "train", data.build_transform(train=False))
        calls = []
        real = ds.__getitem__
        ds.__class__ = type("Counting", (type(ds),), {"__getitem__": lambda s, i: (calls.append(i), real(i))[1]})
        id_sanity(StubTeacher(), ds, n=5)
        self.assertEqual(len(calls), 5)


@unittest.skipUnless(REPO.is_dir() and WEIGHTS.is_file() and all(__import__("importlib").util.find_spec(m) for m in ("yacs", "termcolor")),
                     "external/fast-reid, models/veri_sbs_R50-ibn.pth or yacs / termcolor is missing")
class RealTeacherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from distill.teacher import build_teacher
        from encoders import fastreid

        cls.teacher = build_teacher(WEIGHTS, REPO, "cpu")
        cls.ref, cls.cfg = fastreid.build_reference(WEIGHTS, REPO, "cpu")
        g = torch.Generator().manual_seed(0)
        cls.x = torch.rand(4, 3, 256, 256, generator=g) * 255

    def test_interface_and_scale(self):
        t = self.teacher
        self.assertEqual((t.num_classes, t.feat_dim, t.scale), (575, 2048, 64.0))
        self.assertEqual(self.cfg.MODEL.HEADS.SCALE, 64)
        self.assertFalse(any(p.requires_grad for p in t.parameters()))
        t.train()
        self.assertFalse(t.training or t.model.training)

    def test_feat_equals_build_reference_and_input_untouched(self):
        x = self.x.clone()
        feat, logits = self.teacher(x)
        self.assertTrue(torch.equal(x, self.x))  # FastReID's preprocess_image normalises in place; the wrapper clones
        with torch.no_grad():
            expected = self.ref(self.x.clone())
        self.assertTrue(torch.equal(feat, expected))
        self.assertEqual((tuple(feat.shape), tuple(logits.shape)), ((4, 2048), (4, 575)))
        self.assertFalse(feat.requires_grad or logits.requires_grad)

    def test_logits_match_the_heads_own_cosine_logits(self):
        """The head's training branch (same code path, bottleneck kept in eval so BN uses running stats) computes
        pred_class_logits = s * F.linear(F.normalize(bn_feat), F.normalize(W)); the wrapper must give the same numbers."""
        heads = self.ref.heads
        with torch.no_grad():
            feats = self.ref.backbone(self.ref.preprocess_image(self.x.clone()))
            heads.train()
            heads.bottleneck.eval()
            try:
                head_out = heads(feats, torch.zeros(4, dtype=torch.long))
            finally:
                heads.eval()
        feat, logits = self.teacher(self.x)
        self.assertTrue(torch.allclose(head_out["features"], feat, atol=1e-4))
        self.assertTrue(torch.allclose(head_out["pred_class_logits"], logits, atol=1e-3))
        self.assertTrue(torch.equal(head_out["pred_class_logits"].argmax(1), logits.argmax(1)))
        # and it really is scale * cosine: bounded by the scale, no margin
        self.assertLessEqual(float(logits.abs().max()), 64.0 + 1e-3)
        cos = torch.nn.functional.normalize(feat) @ torch.nn.functional.normalize(heads.classifier.weight).T
        self.assertTrue(torch.allclose(logits, 64.0 * cos, atol=1e-3))
        # the margin-ed logits the head uses for its training loss are NOT these (they depend on targets)
        self.assertFalse(torch.allclose(head_out["cls_outputs"], logits, atol=1e-2))


if __name__ == "__main__":
    unittest.main()
