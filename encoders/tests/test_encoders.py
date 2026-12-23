"""Tests for encoders/. Run from the study folder:
  .venv/bin/python -m unittest discover -s encoders/tests -t .
The real models, real weights and the official repositories are NOT used here.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from encoders import clipreid, common, fastreid, osnet, transreid

ENV_KEYS = ("REID_WEIGHTS", "REID_DEVICE", "REID_REPO", "REID_PREPROC")


def _clean_env():
    return mock.patch.dict(os.environ, {k: "" for k in ENV_KEYS}, clear=False)


class CommonPreprocessingTests(unittest.TestCase):
    def test_shape_dtype_and_channel_order(self):
        img = np.zeros((224, 224, 3), dtype=np.uint8)
        img[:, :, 0] = 255  # B channel (BGR) = 255 -> RGB channel 2 must be 1.0 before normalisation
        batch = common.to_model_batch([img, img], (256, 128), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        self.assertEqual(batch.shape, (2, 3, 256, 128))
        self.assertEqual(batch.dtype, np.float32)
        self.assertTrue(np.allclose(batch[:, 2], 1.0, atol=1e-6))  # blue -> third RGB plane
        self.assertTrue(np.allclose(batch[:, 0], 0.0, atol=1e-6))

    def test_normalisation_values(self):
        img = np.full((50, 60, 3), 128, dtype=np.uint8)
        mean = (0.48145466, 0.4578275, 0.40821073)
        std = (0.26862954, 0.26130258, 0.27577711)
        batch = common.to_model_batch([img], (256, 128), mean, std)
        v = 128 / 255.0
        for c in range(3):
            expected = (v - mean[c]) / std[c]
            self.assertTrue(np.allclose(batch[0, c], expected, atol=1e-3), f"channel {c}")

    def test_empty_batch(self):
        out = common.to_model_batch([], (256, 128), (0.5,) * 3, (0.5,) * 3)
        self.assertEqual(out.shape, (0, 3, 256, 128))
        self.assertEqual(out.dtype, np.float32)

    def test_rejects_non_bgr(self):
        with self.assertRaises(ValueError):
            common.to_model_batch([np.zeros((10, 10), np.uint8)], (256, 128), (0.5,) * 3, (0.5,) * 3)


class MissingWeightsTests(unittest.TestCase):
    def test_each_module_names_reid_weights(self):
        for mod in (osnet, transreid, clipreid):
            with self.subTest(module=mod.__name__), _clean_env():
                with self.assertRaises(RuntimeError) as ctx:
                    mod.encode([np.zeros((224, 224, 3), np.uint8)])
                self.assertIn("REID_WEIGHTS", str(ctx.exception))

    def test_missing_weights_file_is_reported(self):
        with _clean_env(), mock.patch.dict(os.environ, {"REID_WEIGHTS": "/nonexistent/x.pth"}):
            with self.assertRaises(FileNotFoundError) as ctx:
                osnet.encode([np.zeros((224, 224, 3), np.uint8)])
            self.assertIn("REID_WEIGHTS", str(ctx.exception))

    def test_repo_modules_need_reid_repo(self):
        with tempfile.TemporaryDirectory() as td:
            w = Path(td) / "w.pth"
            torch.save({}, w)
            for mod in (transreid, clipreid):
                with self.subTest(module=mod.__name__), _clean_env(), mock.patch.dict(os.environ, {"REID_WEIGHTS": str(w)}):
                    with self.assertRaises(RuntimeError) as ctx:
                        mod.encode([np.zeros((224, 224, 3), np.uint8)])
                    self.assertIn("REID_REPO", str(ctx.exception))

    @unittest.skipIf(torch.cuda.is_available(), "CUDA is available here")
    def test_cuda_without_cuda_is_an_error(self):
        with tempfile.TemporaryDirectory() as td:
            w = Path(td) / "w.pth"
            torch.save({}, w)
            with _clean_env(), mock.patch.dict(os.environ, {"REID_WEIGHTS": str(w), "REID_DEVICE": "cuda"}):
                with self.assertRaises(RuntimeError) as ctx:
                    common.device_name()
                self.assertIn("cuda", str(ctx.exception))


class ManifestTests(unittest.TestCase):
    REQUIRED = {"model_name", "preproc_mode", "split_sha256", "checkpoint", "checkpoint_sha256", "embedding_dim",
                "input_size", "normalisation", "device", "torch", "created"}

    def test_writes_required_keys_and_correct_sha256(self):
        payload = b"fake checkpoint bytes\n" * 1000
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt.pth"
            ckpt.write_bytes(payload)
            out = Path(td) / "templates" / "osnet__letterbox"
            with _clean_env():
                path = common.write_manifest(out, "osnet", "letterbox", ckpt, embedding_dim=512,
                                             normalisation={"mean": [0.485, 0.456, 0.406]}, device="cpu")
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(self.REQUIRED <= set(data), set(self.REQUIRED) - set(data))
        self.assertIsNone(data["split_sha256"])
        self.assertEqual(data["model_name"], "osnet")
        self.assertEqual(data["preproc_mode"], "letterbox")
        self.assertEqual(data["checkpoint_sha256"], hashlib.sha256(payload).hexdigest())
        self.assertEqual(data["embedding_dim"], 512)
        self.assertEqual(data["input_size"], [256, 128])

    def test_explicit_sha256_is_used_as_given(self):
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "c.pth"
            ckpt.write_bytes(b"abc")
            path = common.write_manifest(td, "clipreid", "unpad_stretch", ckpt, "deadbeef")
            self.assertEqual(json.loads(path.read_text())["checkpoint_sha256"], "deadbeef")


class OsnetFakeModelTests(unittest.TestCase):
    """Runs osnet.encode with a fake 'torchreid' module (tiny net with the same call interface)."""

    DIM = 16

    class TinyReID(torch.nn.Module):
        def __init__(self, num_classes: int, dim: int):
            super().__init__()
            self.backbone = torch.nn.Conv2d(3, dim, kernel_size=1)
            self.classifier = torch.nn.Linear(dim, num_classes)

        def forward(self, x):
            assert tuple(x.shape[1:]) == (3, 256, 128), x.shape  # encoder must feed 256x128 RGB
            return self.backbone(x).mean(dim=(2, 3))  # feature before the classifier

    def _fake_torchreid(self):
        dim = self.DIM

        def build_model(name, num_classes, loss, pretrained):
            self.assertEqual(name, "osnet_x1_0")
            return OsnetFakeModelTests.TinyReID(num_classes, dim)

        mod = types.ModuleType("torchreid")
        mod.models = types.SimpleNamespace(build_model=build_model)
        return mod

    def test_encode_shape_dtype_and_manifest_dim(self):
        torch.manual_seed(0)
        src = self.TinyReID(num_classes=5, dim=self.DIM)
        with tempfile.TemporaryDirectory() as td:
            w = Path(td) / "osnet_fake.pth"
            torch.save(src.state_dict(), w)
            rng = np.random.default_rng(0)
            imgs = [rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8) for _ in range(3)]
            with _clean_env(), mock.patch.dict(os.environ, {"REID_WEIGHTS": str(w)}), \
                    mock.patch.dict(sys.modules, {"torchreid": self._fake_torchreid()}):
                common._CACHE.clear()
                osnet.EMBEDDING_DIM = None
                out = osnet.encode(imgs)
                self.assertEqual(out.shape, (3, self.DIM))
                self.assertEqual(out.dtype, np.float32)
                self.assertEqual(osnet.EMBEDDING_DIM, self.DIM)
                again = osnet.encode(imgs)  # cached model, same result
                self.assertTrue(np.allclose(out, again))
                empty = osnet.encode([])
                self.assertEqual(empty.shape, (0, self.DIM))
        common._CACHE.clear()

    def test_missing_torchreid_is_clear_error(self):
        with tempfile.TemporaryDirectory() as td:
            w = Path(td) / "w.pth"
            torch.save(self.TinyReID(5, self.DIM).state_dict(), w)
            with _clean_env(), mock.patch.dict(os.environ, {"REID_WEIGHTS": str(w)}), mock.patch.dict(sys.modules, {"torchreid": None}):
                common._CACHE.clear()
                with self.assertRaises(ImportError) as ctx:
                    osnet.encode([np.zeros((224, 224, 3), np.uint8)])
                self.assertIn("torchreid", str(ctx.exception))
        common._CACHE.clear()


ROOT = Path(__file__).resolve().parents[2]
FASTREID_REPO = ROOT / "external" / "fast-reid"
FASTREID_WEIGHTS = ROOT / "models" / "veri_sbs_R50-ibn.pth"


def _structured_crops(n: int, seed: int = 0):
    """Vehicle-like BGR crops of different sizes: coloured body, dark windows, bright lights, a little noise."""
    rng = np.random.default_rng(seed)
    crops = []
    for i in range(n):
        h, w = int(rng.integers(90, 200)), int(rng.integers(100, 260))
        img = np.empty((h, w, 3), np.uint8)
        img[:] = rng.integers(40, 220, size=3)
        img[: h // 3, w // 5: 4 * w // 5] = 25
        img[2 * h // 3:, : w // 6] = 240
        img[2 * h // 3:, 5 * w // 6:] = 240
        img = np.clip(img.astype(np.int16) + rng.integers(-12, 12, size=img.shape), 0, 255).astype(np.uint8)
        crops.append(img)
    return crops


_FASTREID_PACKAGES = all(importlib.util.find_spec(m) for m in ("yacs", "termcolor"))


@unittest.skipUnless(FASTREID_REPO.is_dir() and FASTREID_WEIGHTS.is_file() and _FASTREID_PACKAGES,
                     "external/fast-reid, models/veri_sbs_R50-ibn.pth or yacs or termcolor is missing")
class FastReidRealModelTests(unittest.TestCase):
    """Real SBS R50-ibn VeRi checkpoint on CPU (see scripts/download_fastreid_veri.sh)."""

    @classmethod
    def setUpClass(cls):
        cls.env = mock.patch.dict(os.environ, {"REID_WEIGHTS": str(FASTREID_WEIGHTS), "REID_REPO": str(FASTREID_REPO), "REID_DEVICE": "cpu"})
        cls.env.start()
        common._CACHE.clear()
        cls.crops = _structured_crops(3)

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        common._CACHE.clear()

    def test_shape_dtype_finite_and_documented_dim(self):
        out = fastreid.encode(self.crops)
        self.assertEqual(out.shape, (3, 2048))
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.isfinite(out).all())
        self.assertEqual(fastreid.EMBEDDING_DIM, 2048)
        self.assertEqual(fastreid.encode([]).shape, (0, 2048))

    def test_deterministic(self):
        self.assertTrue(np.array_equal(fastreid.encode(self.crops), fastreid.encode(self.crops)))

    def test_batch_invariance(self):
        batch = fastreid.encode(self.crops)
        singles = np.concatenate([fastreid.encode([c]) for c in self.crops])
        self.assertLess(float(np.abs(batch - singles).max()), 1e-4)

    def test_same_as_fastreid_dataset_test_path(self):
        """Reference built without the encoder's loader: get_cfg + build_model + load_state_dict, and FastReID's
        dataset test transform (build_transforms(cfg, is_train=False): PIL Resize bicubic + ToTensor), one image at a time."""
        from PIL import Image

        fastreid._stub_apex()
        common.repo_path()
        from fastreid.config import get_cfg
        from fastreid.modeling.meta_arch import build_model

        # fastreid/data/__init__ imports the datasets, torch._six and tabulate, none of which the transforms need:
        # an empty package object with the right __path__ lets fastreid.data.transforms import on its own
        data_pkg = types.ModuleType("fastreid.data")
        data_pkg.__path__ = [str(FASTREID_REPO / "fastreid" / "data")]
        sys.modules.setdefault("fastreid.data", data_pkg)  # not mock.patch.dict: it would also drop every module imported meanwhile
        from fastreid.data.transforms import build_transforms

        state = torch.load(FASTREID_WEIGHTS, map_location="cpu", weights_only=True)["model"]
        cfg = get_cfg()
        cfg.merge_from_file(str(FASTREID_REPO / fastreid.OFFICIAL_CONFIG))
        cfg.MODEL.BACKBONE.PRETRAIN = False
        cfg.MODEL.DEVICE = "cpu"
        cfg.MODEL.HEADS.NUM_CLASSES = int(state["heads.classifier.weight"].shape[0])
        self.assertEqual(list(cfg.INPUT.SIZE_TEST), [256, 256])
        model = build_model(cfg)
        missing, unexpected = model.load_state_dict(state, strict=False)
        self.assertEqual((missing, unexpected), ([], ["heads.bnneck.num_batches_tracked"]))
        model.eval()
        transform = build_transforms(cfg, is_train=False)
        mine = fastreid.encode(self.crops[:2])
        for i, crop in enumerate(self.crops[:2]):
            tensor = transform(Image.fromarray(np.ascontiguousarray(crop[:, :, ::-1])))[None]
            with torch.no_grad():
                ref = model({"images": tensor}).numpy()[0]
            self.assertLess(float(np.abs(ref - mine[i]).max()), 1e-5, f"image {i}")

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "cv2 is missing")
    def test_cv2_resize_variant_differs_on_large_crops(self):
        """demo/predictor.py resizes with cv2.INTER_CUBIC (no antialiasing); report how far it is from the PIL path."""
        import cv2

        rng = np.random.default_rng(1)
        big = cv2.resize(_structured_crops(1, seed=5)[0], (1080, 700), interpolation=cv2.INTER_NEAREST)
        big = np.clip(big.astype(np.int16) + rng.integers(-30, 30, size=big.shape), 0, 255).astype(np.uint8)
        pil = fastreid.encode([big])[0]
        model, device = fastreid._get_model()
        rgb = np.ascontiguousarray(big[:, :, ::-1])
        arr = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_CUBIC).astype("float32").transpose(2, 0, 1)[None]
        alt = common.forward_features(model, arr, device)[0]
        cos = float(pil @ alt / (np.linalg.norm(pil) * np.linalg.norm(alt)))
        print(f"cosine PIL-bicubic vs cv2-INTER_CUBIC on a 1080x700 crop: {cos:.4f}")
        self.assertLess(cos, 1.0)

    def test_identical_crop_has_cosine_one(self):
        out = fastreid.encode([self.crops[0], self.crops[0]])
        out = out / np.linalg.norm(out, axis=1, keepdims=True)
        self.assertAlmostEqual(float(out[0] @ out[1]), 1.0, places=5)


class FastReidStrictLoadTests(unittest.TestCase):
    def test_missing_files_are_reported(self):
        with _clean_env():
            with self.assertRaises(RuntimeError) as ctx:
                fastreid.encode([np.zeros((50, 50, 3), np.uint8)])
            self.assertIn("REID_WEIGHTS", str(ctx.exception))

    def test_needs_reid_repo(self):
        with tempfile.TemporaryDirectory() as td:
            w = Path(td) / "w.pth"
            torch.save({}, w)
            with _clean_env(), mock.patch.dict(os.environ, {"REID_WEIGHTS": str(w)}):
                with self.assertRaises(RuntimeError) as ctx:
                    fastreid.encode([np.zeros((50, 50, 3), np.uint8)])
                self.assertIn("REID_REPO", str(ctx.exception))

    def test_preprocessing_is_rgb_float_0_255(self):
        img = np.zeros((40, 30, 3), np.uint8)
        img[:, :, 0] = 255  # blue in BGR
        batch = fastreid.to_batch([img])
        self.assertEqual(batch.shape, (1, 3, 256, 256))
        self.assertEqual(batch.dtype, np.float32)
        self.assertTrue(np.allclose(batch[0, 2], 255.0) and np.allclose(batch[0, :2], 0.0))


class StudentEncoderTests(unittest.TestCase):
    """encoders.student on distilled checkpoints with a 128-d and a 256-d embedding (random weights, nothing downloaded)."""

    def _checkpoint(self, td, embed_dim, backbone="osnet_x0_5"):
        from distill.models import build_student, save_student

        m = build_student({"backbone": backbone, "student_input": [64, 32], "num_classes": 5, "teacher_dim": 16, "embed_dim": embed_dim})
        m.train()(torch.rand(4, 3, 64, 32) * 255)  # BN statistics away from their init
        path = Path(td) / f"e{embed_dim}.pth"
        save_student(path, m, epoch=1)
        return path, m.eval()

    def test_embedding_dim_comes_from_the_checkpoint(self):
        from encoders import student

        crops = [np.random.default_rng(i).integers(0, 255, size=(60 + i, 40, 3), dtype=np.uint8) for i in range(3)]
        with tempfile.TemporaryDirectory() as td:
            for dim, backbone in ((128, "osnet_x0_5"), (256, "osnet_x0_5"), (128, "resnet18")):
                path, model = self._checkpoint(td, dim, backbone)
                with _clean_env(), mock.patch.dict(os.environ, {"REID_WEIGHTS": str(path), "REID_DEVICE": "cpu"}):
                    common._CACHE.clear()
                    self.assertEqual(student.encode([]).shape, (0, dim))  # known before any crop was encoded
                    self.assertEqual(student.EMBEDDING_DIM, dim)
                    out = student.encode(crops)
                    self.assertEqual((out.shape, out.dtype), ((3, dim), np.float32))
                    with torch.no_grad():
                        expected = model.encode(torch.from_numpy(fastreid.to_batch(crops))).numpy()
                    np.testing.assert_allclose(out, expected, atol=1e-5)
        common._CACHE.clear()

    def test_weights_are_required(self):
        from encoders import student

        with _clean_env():
            with self.assertRaises(RuntimeError) as ctx:
                student.encode([np.zeros((50, 50, 3), np.uint8)])
            self.assertIn("REID_WEIGHTS", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
