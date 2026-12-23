"""ImageNet weights on a machine without internet: a clear message, and a local weights file (student.pretrained_path)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests
import torch
import torchreid

from distill import models, train
from distill.tests.helpers import StubTeacher, make_fake_veri
from distill.tests.test_train import tiny

_real_build = torchreid.models.build_model


def _offline_build(name, num_classes, loss, pretrained):
    if pretrained:  # what gdown does without internet
        raise requests.exceptions.ConnectionError("HTTPSConnectionPool(host='drive.google.com', port=443): Network is unreachable")
    return _real_build(name=name, num_classes=num_classes, loss=loss, pretrained=False)


def _cfg(**kw):
    return {"backbone": "osnet_x0_25", "student_input": [64, 32], "num_classes": 5, "teacher_dim": 16, **kw}


class PretrainedOfflineTests(unittest.TestCase):
    def test_download_failure_names_the_two_ways_out(self):
        with mock.patch("torchreid.models.build_model", _offline_build):
            with self.assertRaises(RuntimeError) as ctx:
                models.build_student(_cfg(pretrained=True))
            msg = str(ctx.exception)
            self.assertIn("no internet", msg)
            self.assertIn("student.pretrained=false", msg)
            self.assertIn("student.pretrained_path", msg)
            self.assertIn("osnet_x0_25_imagenet.pth", msg)
            self.assertIn("drive.google.com", msg)  # torchreid's URL of the file
            models.build_student(_cfg(pretrained=False))  # the offline-safe option works

    def test_a_bad_backbone_name_is_not_blamed_on_the_network(self):
        with mock.patch("torchreid.models.build_model", _offline_build):
            with self.assertRaises(Exception) as ctx:
                models.build_student(_cfg(backbone="osnet_does_not_exist", source="torchreid", pretrained=True))
        self.assertNotIn("no internet", str(ctx.exception))

    def test_local_weights_file(self):
        src = models.build_student(_cfg())
        with tempfile.TemporaryDirectory() as td:
            plain, prefixed = Path(td) / "plain.pth", Path(td) / "module.pth"
            sd = src.backbone.net.state_dict()
            torch.save(sd, plain)
            torch.save({"state_dict": {f"module.{k}": v for k, v in sd.items()}}, prefixed)  # DataParallel-style wrapper
            for path in (plain, prefixed):
                with mock.patch("torchreid.models.build_model", _offline_build):  # nothing may be downloaded
                    dst = models.build_student(_cfg(pretrained=True, pretrained_path=str(path)))
                for (k, a), (_, b) in zip(src.backbone.net.state_dict().items(), dst.backbone.net.state_dict().items()):
                    self.assertTrue(torch.equal(a, b), k)
            with self.assertRaises(FileNotFoundError):
                models.build_student(_cfg(pretrained_path=str(Path(td) / "nope.pth")))
            wrong = Path(td) / "wrong.pth"
            torch.save({"layer.weight": torch.zeros(3)}, wrong)
            with self.assertRaises(ValueError) as ctx:
                models.build_student(_cfg(pretrained_path=str(wrong)))
            self.assertIn("wrong file for this backbone", str(ctx.exception))
            # a checkpoint remembers the path but loading it never reads the file
            models.save_student(Path(td) / "s.pth", dst)
            plain.unlink()
            prefixed.unlink()
            loaded, ckpt = models.load_student(Path(td) / "s.pth")
            self.assertIsNone(loaded.student_config["pretrained_path"])
            self.assertIsNotNone(ckpt["student_config"]["pretrained_path"])

    def test_train_stops_with_the_message_and_trains_with_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fake_veri(Path(tmp) / "veri")
            with mock.patch("torchreid.models.build_model", _offline_build):
                with self.assertRaises(SystemExit) as ctx:
                    train.run(tiny(tmp, root, **{"student.pretrained": True}), teacher=StubTeacher())
                self.assertIn("student.pretrained=false", str(ctx.exception))
                weights = Path(tmp) / "w.pth"
                torch.save(models.build_student(_cfg()).backbone.net.state_dict(), weights)
                cfg = tiny(tmp, root, **{"student.pretrained": True, "student.pretrained_path": str(weights), "train.epochs": 1, "train.warmup_epochs": 0,
                                         "output.overwrite": True})
                train.run(cfg, teacher=StubTeacher())
                self.assertTrue((Path(tmp) / "exp" / "t" / "best.pth").is_file())


if __name__ == "__main__":
    unittest.main()
