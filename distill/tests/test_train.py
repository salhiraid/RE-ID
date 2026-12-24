from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import yaml

from distill import train
from distill.models import load_student
from distill.tests.helpers import NUM_CLASSES, StubTeacher, make_fake_veri

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs" / "distill"


def tiny(tmp, root, name="osnet_x0_25_e128", **extra) -> dict:
    """A config for the fake tree: tiny student input, P=3 x K=2, 2 epochs x 2 batches, eval on, nothing downloaded or shared."""
    over = {"id": "t", "data.root": str(root), "data.num_workers": 0, "student.pretrained": False, "student.student_input": [64, 32],
            "train.p": 3, "train.k": 2, "train.epochs": 2, "train.batches_per_epoch": 2, "train.warmup_epochs": 1, "eval.every": 1,
            "eval.batch": 8, "eval.workers": 0, "output.dir": str(Path(tmp) / "exp"), "output.log_md": str(Path(tmp) / "LOG.md")}
    over.update(extra)
    return train.load_config(CONFIGS / f"{name}.yaml", over)


class ConfigTests(unittest.TestCase):
    def test_all_shipped_configs_load_with_inheritance(self):
        for p in sorted(CONFIGS.glob("*.yaml")):
            if p.name == "sweep.yaml":  # the run list of distill.sweep, not a train config
                continue
            with self.subTest(config=p.name):
                cfg = train.load_config(p)
                self.assertEqual(cfg["id"], p.stem)
                self.assertEqual(cfg["train"]["p"] * cfg["train"]["k"], 64)
                self.assertTrue(cfg["student"]["pretrained"])
        self.assertEqual(train.load_config(CONFIGS / "mobilenetv3_e256.yaml")["student"]["backbone"], "mobilenetv3_large_100")
        self.assertEqual(train.load_config(CONFIGS / "osnet_x0_5_e256.yaml")["train"]["epochs"], 120)
        embed = {p.stem: train.load_config(p)["student"]["embed_dim"] for p in CONFIGS.glob("*_e*.yaml")}
        self.assertEqual(len(embed), 9)
        for stem, dim in embed.items():
            self.assertEqual(dim, int(stem.rsplit("_e", 1)[1]), stem)  # the file suffix is the embedding size
        self.assertIsNone(train.load_config(CONFIGS / "base.yaml")["student"]["embed_dim"])

    def test_merge_dicts_replace_lists_and_overrides(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "mid.yaml").write_text("base: " + str(CONFIGS / "base.yaml") + "\nstudent: {student_input: [128, 128]}\ntrain: {lr: 0.1}\n")
            (Path(td) / "leaf.yaml").write_text("base: mid.yaml\ntrain: {epochs: 7, warmup_epochs: 1}\nloss: {weights: {id: 0}}\n")
            cfg = train.load_config(Path(td) / "leaf.yaml", {"train.k": 2})
        self.assertEqual((cfg["train"]["lr"], cfg["train"]["epochs"], cfg["train"]["k"]), (0.1, 7, 2))
        self.assertEqual(cfg["student"]["student_input"], [128, 128])
        self.assertEqual(cfg["student"]["backbone"], "osnet_x0_25")  # from base.yaml, kept
        self.assertEqual(cfg["loss"]["weights"]["id"], 0)
        self.assertEqual(cfg["loss"]["weights"]["embed"], 1.0)  # dict merged

    def test_base_cycle(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "a.yaml").write_text("base: b.yaml\n")
            (Path(td) / "b.yaml").write_text("base: a.yaml\n")
            with self.assertRaises(SystemExit) as ctx:
                train.load_config(Path(td) / "a.yaml")
        self.assertIn("cycle", str(ctx.exception))

    def test_validation_errors_are_clear(self):
        cases = {
            "train.lrr": (1, "unknown key 'train.lrr'"),
            "bogus": (1, "unknown key"),
            "train.p": ("sixteen", "train.p must be int"),
            "train.amp": (1, "train.amp must be bool"),
            "train.lr": (-1, "train.lr must be >= 0"),
            "train.epochs": (0, "train.epochs must be >= 1"),
            "train.optimizer": ("rmsprop", "one of ['sgd', 'adamw']"),
            "train.k": (1, "triplet loss needs train.k >= 2"),
            "student.student_input": ([256], "[H, W]"),
            "student.source": ("keras", "student.source must be one of"),
            "student.embed_dim": (300, "above the maximum of 256"),
            "student.embed_dim ": (0, "null or an integer >= 1"),
            "student.embed_dim  ": ("128", "student.embed_dim must be int"),
            "loss.smoothing": ("l2", "loss.smoothing must be one of"),
            "data.label_order": ("alpha", "data.label_order must be one of"),
            "loss.weights": ({"foo": 1}, "unknown loss weights"),
            "loss.triplet_margin": ("a", "must be float"),
            "loss.embed_kind": ("l3", "loss.embed_kind must be one of"),
            "data.aug": ({"flip": 1}, "unknown augmentation keys"),
            "device": ("tpu", "device must be"),
            "id": ("a/b", "id 'a/b'"),
            "train.warmup_epochs": (999, "warmup_epochs"),
            "eval.max_query": (0, "eval.max_query must be >= 1"),
            "eval.max_gallery": ("all", "eval.max_gallery must be int"),
        }
        for key, (value, text) in cases.items():
            with self.subTest(key=key), self.assertRaises(SystemExit) as ctx:
                train.load_config(CONFIGS / "osnet_x0_25_e128.yaml", {key.strip(): value})
            self.assertIn(text, str(ctx.exception))
        cfg = train.load_config(CONFIGS / "resnet18_e256.yaml", {"student.embed_dim": 300, "student.allow_large_embed": True})
        self.assertEqual(cfg["student"]["embed_dim"], 300)  # the cap is lifted on purpose
        with self.assertRaises(SystemExit):
            train.load_config(CONFIGS / "osnet_x0_25_e128.yaml", {"loss": {"weights": {k: 0 for k in ("embed", "relation", "logit", "id", "triplet")}}})

    def test_set_parsing_and_env_fallbacks(self):
        self.assertEqual(train.parse_sets(["train.epochs=2", "student.student_input=[64, 32]", "id=x"]),
                         {"train.epochs": 2, "student.student_input": [64, 32], "id": "x"})
        with self.assertRaises(SystemExit):
            train.parse_sets(["novalue"])
        env = {"VERI_ROOT": "/v", "REID_WEIGHTS": "/w.pth", "REID_REPO": "/r", "REID_DEVICE": "cuda"}
        with mock.patch.dict(os.environ, env):
            cfg = train.load_config(CONFIGS / "osnet_x0_25_e128.yaml")
        self.assertEqual((cfg["data"]["root"], cfg["teacher"]["weights"], cfg["teacher"]["repo"], cfg["device"]), ("/v", "/w.pth", "/r", "cuda"))
        with mock.patch.dict(os.environ, env):
            cfg = train.load_config(CONFIGS / "osnet_x0_25_e128.yaml", {"data.root": "/other"})
        self.assertEqual(cfg["data"]["root"], "/other")  # config beats env

    def test_lr_schedule(self):
        f = lambda it: train.lr_at(it, 100, 10, 0.1, 0.001, 0.01)  # noqa: E731
        self.assertAlmostEqual(f(0), 0.001)
        self.assertAlmostEqual(f(10), 0.1)
        self.assertAlmostEqual(f(100), 0.001)
        self.assertTrue(all(f(i) >= f(i + 1) for i in range(10, 99)))


class TrainRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.root = make_fake_veri(Path(cls.td.name) / "veri")

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def _run(self, tmp, name="osnet_x0_25_e128", **kw):
        run_kw = {k: kw.pop(k) for k in ("resume", "stop_after") if k in kw}
        return train.run(tiny(tmp, self.root, name, **kw), teacher=StubTeacher(), **run_kw)

    def test_smoke_writes_all_artifacts(self):
        for name in ("osnet_x0_5_e128", "resnet18_e256"):
            with self.subTest(student=name), tempfile.TemporaryDirectory() as tmp:
                m = self._run(tmp, name, **{"output.tensorboard": True})
                out = Path(tmp) / "exp" / "t"
                for f in ("config.yaml", "log.jsonl", "best.pth", "last.pth", "metrics.json"):
                    self.assertTrue((out / f).is_file(), f)
                self.assertTrue(any((out / "tb").iterdir()))
                lines = [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()]
                self.assertEqual([e["epoch"] for e in lines], [1, 2])
                for e in lines:
                    self.assertTrue(np.isfinite(e["loss"]["total"]) and set(e["loss"]) == {"embed", "relation", "logit", "id", "triplet", "total"})
                    self.assertTrue(0 <= e["eval"]["mAP"] <= 1 and "rank1" in e["eval"])
                self.assertGreater(lines[0]["lr"], lines[1]["lr"])
                saved = yaml.safe_load((out / "config.yaml").read_text())
                self.assertEqual(saved["student"]["backbone"], name.rsplit("_e", 1)[0])
                met = json.loads((out / "metrics.json").read_text())
                self.assertEqual(met, json.loads(json.dumps(m)))
                self.assertTrue(met["finished"] and met["epochs_done"] == 2)
                self.assertEqual(met["input_size"], [64, 32])
                self.assertLess(met["params"]["deploy"], met["params"]["total"])
                self.assertIsNotNone(met["best"]["mAP"])
                self.assertEqual(met["feat_dim"], {"osnet_x0_5_e128": 128, "resnet18_e256": 256}[name])
                self.assertEqual(met["embed_dim"], met["feat_dim"])
                self.assertEqual(met["teacher_dim"], 32)
                model, ckpt = load_student(out / "best.pth")  # a plain student checkpoint
                self.assertEqual(ckpt["student_config"]["num_classes"], NUM_CLASSES)
                self.assertEqual(model.student_config["teacher_dim"], 32)  # from the stub teacher
                load_student(out / "last.pth")  # last.pth is one too (extra keys ignored)
                row = (Path(tmp) / "LOG.md").read_text().splitlines()[-1]
                self.assertIn("| t |", row)
                self.assertIn(name.rsplit("_e", 1)[0] + ", embed " + name.rsplit("_e", 1)[1], row)

    def test_speed_eval_subset_and_memory_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = self._run(tmp, **{"eval.max_query": 2, "eval.max_gallery": 5})
            out = Path(tmp) / "exp" / "t"
            last = [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()][-1]
            self.assertEqual(last["eval_images"], 2 + 5)  # 2 queries + a gallery cut to 5 images
            self.assertGreater(last["sec_per_batch"], 0)
            self.assertGreater(last["eval_seconds"], 0)
            self.assertNotIn("peak_mem_mib", last)  # cpu: no CUDA memory statistics
            self.assertNotIn("peak_mem_mib", m)
            self.assertEqual((m["train_images"], m["batches_per_epoch"]), (36, 2))  # 6 pids x 3 cameras x 2 images
            self.assertGreater(m["sec_per_batch"], 0)
            self.assertGreater(m["eval_seconds_per_image"], 0)
            self.assertIsNotNone(m["best"]["mAP"])
        with tempfile.TemporaryDirectory() as tmp:
            self._run(tmp)  # no subset: 12 queries + 24 gallery images
            self.assertEqual(json.loads((Path(tmp) / "exp" / "t" / "log.jsonl").read_text().splitlines()[-1])["eval_images"], 12 + 24)

    def test_resume_continues_epoch_and_lr(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            self._run(a, **{"train.epochs": 3, "train.warmup_epochs": 1})
            self._run(b, **{"train.epochs": 3, "train.warmup_epochs": 1, "stop_after": 1})
            part = json.loads((Path(b) / "exp" / "t" / "metrics.json").read_text())
            self.assertFalse(part["finished"])
            self.assertFalse((Path(b) / "LOG.md").exists())  # no LOG line before the run finishes
            with self.assertRaises(SystemExit):  # an existing, non-empty folder without --resume
                self._run(b, **{"train.epochs": 3, "train.warmup_epochs": 1})
            self._run(b, resume=True, **{"train.epochs": 3, "train.warmup_epochs": 1})
            read = lambda d: [json.loads(x) for x in (Path(d) / "exp" / "t" / "log.jsonl").read_text().splitlines()]  # noqa: E731
            full, resumed = read(a), read(b)
            self.assertEqual([e["epoch"] for e in resumed], [1, 2, 3])
            for e1, e2 in zip(full, resumed):
                self.assertEqual(e1["lr"], e2["lr"])
            for e1, e2 in zip(full[1:], resumed[1:]):  # epochs after the resume point: same data order, same updates
                self.assertAlmostEqual(e1["loss"]["total"], e2["loss"]["total"], places=4)
            exp = train.lr_at(5, 6, 2, 0.05, 1e-5, 0.01)
            self.assertAlmostEqual(resumed[2]["lr"], exp)
            self.assertEqual(sum(x.startswith("| 20") for x in (Path(b) / "LOG.md").read_text().splitlines()), 1)  # one LOG line, at the end
            self.assertTrue(json.loads((Path(b) / "exp" / "t" / "metrics.json").read_text())["finished"])

    def test_resume_refuses_a_changed_config_unless_forced(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._run(tmp, **{"train.epochs": 3, "train.warmup_epochs": 1, "stop_after": 1})
            out = Path(tmp) / "exp" / "t"
            original = (out / "config.yaml").read_text()
            with self.assertRaises(SystemExit) as ctx:
                self._run(tmp, resume=True, **{"train.epochs": 3, "train.warmup_epochs": 1, "train.lr": 0.1, "loss.relation_temp": 0.2})
            msg = str(ctx.exception)
            self.assertIn("train.lr: 0.05 -> 0.1", msg)
            self.assertIn("loss.relation_temp", msg)
            self.assertIn("--force-resume", msg)
            self.assertNotIn("data.num_workers", msg)
            self.assertEqual((out / "config.yaml").read_text(), original)
            # an unrelated change (output / eval) is fine, and so is the same config: config.yaml stays untouched
            self._run(tmp, resume=True, stop_after=1, **{"train.epochs": 3, "train.warmup_epochs": 1, "eval.batch": 4})
            self.assertEqual((out / "config.yaml").read_text(), original)
            self.assertFalse(list(out.glob("config.resume_*.yaml")))
            # forced: runs, config.yaml kept, the new config recorded next to it
            train.run(tiny(tmp, self.root, **{"train.epochs": 3, "train.warmup_epochs": 1, "train.lr": 0.1}), teacher=StubTeacher(), resume=True, force_resume=True)
            self.assertEqual((out / "config.yaml").read_text(), original)
            self.assertEqual(yaml.safe_load((out / "config.resume_1.yaml").read_text())["train"]["lr"], 0.1)

    def test_resume_restores_the_teacher_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            kw = {"train.epochs": 2, "train.warmup_epochs": 1, "eval.teacher_reference": True}
            m1 = self._run(tmp, stop_after=1, **kw)
            self.assertIsNotNone(m1["teacher_reference"])
            (Path(tmp) / "exp" / "t" / "metrics.json").unlink()  # the reference must come from last.pth, not from metrics.json
            m2 = self._run(tmp, resume=True, **kw)
            self.assertEqual(m2["teacher_reference"], m1["teacher_reference"])
            self.assertIn("teacher mAP", (Path(tmp) / "LOG.md").read_text())

    def test_overwrite_keeps_the_old_run_when_a_guard_fails(self):
        class Rolled(StubTeacher):
            def forward(self, x):
                feat, logits = super().forward(x)
                return feat, logits.roll(1, dims=1)

        with tempfile.TemporaryDirectory() as tmp:
            self._run(tmp)
            out = Path(tmp) / "exp" / "t"
            before = {f.name: f.read_bytes() for f in out.iterdir() if f.is_file()}
            for bad, kw in ((Rolled(), {}), (StubTeacher(num_classes=7), {})):  # sanity guard, label-count guard
                with self.assertRaises(SystemExit):
                    train.run(tiny(tmp, self.root, **{"output.overwrite": True}), teacher=bad)
                self.assertEqual({f.name: f.read_bytes() for f in out.iterdir() if f.is_file()}, before)
            self._run(tmp, **{"output.overwrite": True, "train.epochs": 1, "train.warmup_epochs": 0})  # guards pass: replaced
            self.assertEqual(len((out / "log.jsonl").read_text().splitlines()), 1)

    def test_log_md_null_skips_the_log_line(self):
        self.assertIsNone(train.load_config(CONFIGS / "resnet18_e128.yaml", {"output.log_md": None})["output"]["log_md"])
        with self.assertRaises(SystemExit):
            train.load_config(CONFIGS / "resnet18_e128.yaml", {"output.dir": None})

    def test_yaml_scientific_notation_and_fractional_numbers(self):
        self.assertEqual(train.parse_sets(["train.min_lr=1e-5", "train.lr=5E-2", "id=1e", "train.warmup_epochs=0.5"]),
                         {"train.min_lr": 1e-5, "train.lr": 0.05, "id": "1e", "train.warmup_epochs": 0.5})
        cfg = train.load_config(CONFIGS / "resnet18_e128.yaml", train.parse_sets(["train.min_lr=1e-6", "train.warmup_epochs=2.5", "student.cls_scale=30.5"]))
        self.assertEqual((cfg["train"]["min_lr"], cfg["train"]["warmup_epochs"], cfg["student"]["cls_scale"]), (1e-6, 2.5, 30.5))
        with tempfile.TemporaryDirectory() as td:  # the same in a file
            (Path(td) / "c.yaml").write_text(f"base: {CONFIGS / 'base.yaml'}\ntrain: {{lr: 2e-2, min_lr: 1e-5}}\n")
            self.assertEqual(train.load_config(Path(td) / "c.yaml")["train"]["lr"], 0.02)
        with self.assertRaises(SystemExit):
            train.load_config(CONFIGS / "resnet18_e128.yaml", {"student.cls_scale": "big"})

    def test_resume_without_checkpoint_and_overwrite_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as ctx:
                self._run(tmp, resume=True)
            self.assertIn("last.pth", str(ctx.exception))
            self._run(tmp)
            with self.assertRaises(SystemExit) as ctx:
                self._run(tmp)
            self.assertIn("already exists", str(ctx.exception))
            (Path(tmp) / "exp" / "t" / "notes.txt").write_text("mine")
            self._run(tmp, **{"output.overwrite": True})
            self.assertEqual((Path(tmp) / "exp" / "t" / "notes.txt").read_text(), "mine")  # only known artifacts are replaced
            lines = (Path(tmp) / "exp" / "t" / "log.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 2)  # a fresh log, not appended to the old one

    def test_sanity_guard_aborts_on_wrong_label_map(self):
        class Rolled(StubTeacher):
            def forward(self, x):
                feat, logits = super().forward(x)
                return feat, logits.roll(1, dims=1)  # every argmax is off by one class

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as ctx:
                train.run(tiny(tmp, self.root), teacher=Rolled())
            self.assertIn("sanity", str(ctx.exception))
            self.assertFalse((Path(tmp) / "exp" / "t" / "last.pth").exists())
            cfg = tiny(tmp, self.root, **{"teacher.sanity_min_acc": 0})  # explicit skip trains anyway
            train.run(cfg, teacher=Rolled())
            self.assertTrue((Path(tmp) / "exp" / "t" / "last.pth").is_file())

    def test_label_order_numeric_matches_a_teacher_with_numeric_rows(self):
        class NumericRows(StubTeacher):  # rows follow the NUMERIC pid order 2, 5, 7, 10, 33, 100 (string labels 2, 4, 5, 0, 3, 1)
            def forward(self, x):
                feat, logits = super().forward(x)
                return feat, logits[:, [2, 4, 5, 0, 3, 1]]

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as ctx:  # the default string order does not line up: the guard catches it
                train.run(tiny(tmp, self.root), teacher=NumericRows())
            self.assertIn("sanity", str(ctx.exception))
            cfg = tiny(tmp, self.root, **{"data.label_order": "numeric", "train.epochs": 1, "train.warmup_epochs": 0})
            self.assertEqual(cfg["data"]["label_order"], "numeric")
            train.run(cfg, teacher=NumericRows())  # accuracy 1.0 under the numeric order
            self.assertTrue((Path(tmp) / "exp" / "t" / "last.pth").is_file())

    def test_class_count_mismatch_and_missing_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as ctx:
                train.run(tiny(tmp, self.root), teacher=StubTeacher(num_classes=7))
            self.assertIn("6 identities but the teacher has 7 classifier rows", str(ctx.exception))
            self.assertIn("data.exclude_pids", str(ctx.exception))
            with self.assertRaises(SystemExit) as ctx:
                train.run(tiny(tmp, "/nonexistent"), teacher=StubTeacher())
            self.assertIn("VERI_ROOT", str(ctx.exception))

    def test_exclude_pids_aligns_a_teacher_with_one_class_less(self):
        with tempfile.TemporaryDirectory() as tmp:
            # pid 7 is the last class in FastReID's string order: dropping it leaves the first 5 labels unchanged
            m = train.run(tiny(tmp, self.root, **{"data.exclude_pids": [7], "train.epochs": 1, "train.warmup_epochs": 0}), teacher=StubTeacher(num_classes=5))
            self.assertEqual(m["student"]["num_classes"], 5)
        with self.assertRaises(SystemExit) as ctx:
            tiny(tmp, self.root, **{"data.exclude_pids": ["x"]})
        self.assertIn("exclude_pids", str(ctx.exception))

    def test_eval_off_and_loss_terms_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = self._run(tmp, **{"eval.every": 0, "train.epochs": 1, "train.warmup_epochs": 0, "loss.weights": {"relation": 0, "triplet": 0, "logit": 0}})
            self.assertIsNone(m["best"])
            out = Path(tmp) / "exp" / "t"
            self.assertTrue((out / "best.pth").is_file())
            entry = json.loads((out / "log.jsonl").read_text())
            self.assertEqual(set(entry["loss"]), {"embed", "id", "total"})
            self.assertIsNone(entry["eval"])
            self.assertIn("no eval", (Path(tmp) / "LOG.md").read_text())

    def test_teacher_reference_and_adamw_and_grad_clip(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = self._run(tmp, **{"eval.teacher_reference": True, "train.optimizer": "adamw", "train.lr": 0.001, "train.grad_clip": 1.0,
                                  "train.epochs": 1, "train.warmup_epochs": 0})
            self.assertTrue(0 <= m["teacher_reference"]["mAP"] <= 1)


class EncoderRoundTripTests(unittest.TestCase):
    def test_trained_checkpoint_through_encoders_student(self):
        from encoders import common, student

        with tempfile.TemporaryDirectory() as tmp:
            root = make_fake_veri(Path(tmp) / "veri")
            train.run(tiny(tmp, root, **{"train.epochs": 1, "train.warmup_epochs": 0}), teacher=StubTeacher())
            ckpt = Path(tmp) / "exp" / "t" / "best.pth"
            rng = np.random.default_rng(0)
            crops = [rng.integers(0, 255, size=(70, 90, 3), dtype=np.uint8) for _ in range(3)]
            with mock.patch.dict(os.environ, {"REID_WEIGHTS": str(ckpt), "REID_DEVICE": "cpu"}):
                common._CACHE.clear()
                out = student.encode(crops)
                self.assertEqual(out.shape, (3, 128))
                self.assertEqual(student.encode([]).shape, (0, 128))
                model, _ = load_student(ckpt)
                from distill.data import build_transform
                from PIL import Image

                tf = build_transform({"size": (256, 256)}, train=False)  # the eval / training transform
                x = torch.stack([tf(Image.fromarray(c[:, :, ::-1].copy())) for c in crops])
                with torch.no_grad():
                    self.assertTrue(np.allclose(out, model.encode(x).numpy(), atol=1e-5))
            common._CACHE.clear()


if __name__ == "__main__":
    unittest.main()


WEIGHTS = Path(os.environ.get("REID_WEIGHTS") or ROOT / "models" / "veri_sbs_R50-ibn.pth")
REPO = Path(os.environ.get("REID_REPO") or ROOT / "external" / "fast-reid")


@unittest.skipUnless(REPO.is_dir() and WEIGHTS.is_file() and all(__import__("importlib").util.find_spec(m) for m in ("yacs", "termcolor")),
                     "external/fast-reid, models/veri_sbs_R50-ibn.pth or yacs / termcolor is missing")
class RealTeacherSmokeTests(unittest.TestCase):
    def test_one_batch_with_the_real_teacher(self):
        """575 one-image identities (the teacher has 575 classes), 1 batch of 4 images at 256x256, real SBS R50-ibn on CPU."""
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "veri"
            rng = np.random.default_rng(0)
            for split, pids, cams in (("image_train", range(575), (1,)), ("image_query", range(3), (1,)), ("image_test", range(3), (1, 2))):
                (root / split).mkdir(parents=True)
                for pid in pids:
                    for cam in cams:
                        Image.fromarray(rng.integers(0, 255, size=(40, 48, 3), dtype=np.uint8)).save(root / split / f"{pid + 1:04d}_c{cam:03d}_0.jpg")
            cfg = tiny(tmp, root, **{"data.root": str(root), "teacher.weights": str(WEIGHTS), "teacher.repo": str(REPO), "train.p": 2, "train.k": 2,
                                     "train.epochs": 1, "train.batches_per_epoch": 1, "train.warmup_epochs": 0, "teacher.sanity_images": 8,
                                     "teacher.sanity_min_acc": 0, "student.student_input": [256, 128]})
            m = train.run(cfg)  # builds the real teacher
            self.assertEqual(m["feat_dim"], 128)
            out = Path(tmp) / "exp" / "t"
            entry = json.loads((out / "log.jsonl").read_text())
            self.assertTrue(np.isfinite(entry["loss"]["total"]))
            self.assertEqual(load_student(out / "last.pth")[0].student_config["teacher_dim"], 2048)
            self.assertEqual(load_student(out / "last.pth")[0].student_config["num_classes"], 575)
