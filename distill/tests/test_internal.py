"""Internal vehicles in the training run: dataset, batches, losses, metrics, and a run from build to deployed encoder."""
from __future__ import annotations

import json
import logging
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import yaml
from PIL import Image

from distill import compare, data, internal, losses, train
from distill.models import load_student
from distill.tests.helpers import StubTeacher, make_fake_veri
from internal_dataset.__main__ import load_config
from internal_dataset.build import build
from internal_dataset.tests.helpers import make_scene

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "distill" / "internal"


def make_internal(tmp: Path, videos=5, per_video=8) -> Path:
    make_scene(tmp / "scene", videos=videos, per_video=per_video)
    (tmp / "c.yaml").write_text(f"source: {{root: {tmp / 'scene'}}}\nout_dir: {tmp / 'set'}\nsheets: false\ngroups: {{lookalike_cos: 0.97}}\n"
                                "encoder: internal_dataset.tests.helpers:toy_encode\n")
    build(load_config(tmp / "c.yaml"))
    return tmp / "set"


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logging.disable(logging.WARNING)
        cls.addClassCleanup(logging.disable, logging.NOTSET)
        td = tempfile.TemporaryDirectory()
        cls.addClassCleanup(td.cleanup)
        cls.td = Path(td.name)
        cls.root = make_internal(cls.td)


class DataTests(Base):
    def test_labels_follow_the_veri_classes(self):
        ds = internal.InternalDataset(self.root, "train", data.build_transform(train=False), label_offset=575)
        img, label, cam, path = ds[0]
        self.assertEqual(tuple(img.shape), (3, 256, 256))
        self.assertEqual(sorted(set(ds.labels)), list(range(575, 575 + ds.num_classes)))
        self.assertTrue(Path(path).is_file())
        self.assertFalse(set(ds.videos) & set(internal.InternalDataset(self.root, "val").videos))
        with self.assertRaisesRegex(ValueError, "no crop in split"):
            internal.InternalDataset(self.root, "test")

    def test_occlusion_covers_one_side_only(self):
        ds = internal.InternalDataset(self.root, "train")
        img = data.read_image(ds.rows[0]["path"])
        torch.manual_seed(0)
        for _ in range(10):
            a, b = np.asarray(img, int), np.asarray(ds._occlude(img, 0), int)
            self.assertEqual(a.shape, b.shape)
            cols = np.flatnonzero(np.abs(a - b).max((0, 2)) > 0)
            self.assertTrue(0 < len(cols) <= 0.46 * a.shape[1] + 1)
            self.assertTrue(cols[0] == 0 or cols[-1] == a.shape[1] - 1)

    def test_batches(self):
        ds = internal.InternalDataset(self.root, "train")
        s = internal.LookalikeSampler(ds, p=8, k=4, team=3, seed=1)
        pid = {i: r["pid"] for i, r in enumerate(ds.rows)}
        place = {r["pid"]: (r["video"], r["gid"]) for r in ds.rows}
        pairs, seen, views = 0, Counter(), []
        it = iter(s)
        for _ in range(60):
            b = next(it)
            ids = [pid[i] for i in b]
            self.assertEqual(sorted(Counter(ids).values()), [4] * 8)
            videos = {}
            for p in set(ids):
                self.assertEqual(videos.setdefault(place[p][1], place[p][0]), place[p][0])  # one group, one video
            pairs += len({place[p] for p in set(ids)}) < 8
            seen.update(set(ids))
            views += [len({ds.rows[i]["view"] for i in b[j:j + 4]}) for j in range(0, 32, 4)]
        self.assertGreater(pairs / 60, 0.9)  # look-alikes meet in almost every batch
        self.assertEqual(set(seen), set(place))  # nobody is left out
        self.assertGreater(np.mean(views), 1.8)

    def test_sampler_is_reproducible_per_epoch(self):
        ds = internal.InternalDataset(self.root, "train")
        a, b = internal.LookalikeSampler(ds, 6, 2), internal.LookalikeSampler(ds, 6, 2)
        self.assertEqual(next(iter(a)), next(iter(b)))
        a.set_epoch(1)
        self.assertNotEqual(next(iter(a)), next(iter(b)))
        with self.assertRaisesRegex(ValueError, "lower data.internal.p"):
            internal.LookalikeSampler(ds, 1000, 2)

    def test_camera_effects(self):
        rng = np.random.default_rng(0)
        img = Image.fromarray(rng.integers(0, 256, (90, 160, 3), dtype=np.uint8))
        off = data.CameraEffects(0, (24, 64), 0, 0)
        self.assertTrue((np.asarray(off(img)) == np.asarray(img)).all())
        small = data.CameraEffects(1.0, (24, 64), 0, 0)(img)
        self.assertTrue(24 <= min(small.size) <= 64)
        self.assertAlmostEqual(small.size[0] / small.size[1], 160 / 90, delta=0.1)
        x = np.asarray(data.CameraEffects(0, (24, 64), 1.0, 0)(img), float)
        self.assertLess(np.abs(np.diff(x, axis=1)).mean(), 0.7 * np.abs(np.diff(x, axis=0)).mean())  # smooth along the road only
        flat = Image.new("RGB", (90, 60), (10, 200, 77))
        self.assertTrue((np.asarray(data.CameraEffects(0, (24, 64), 1.0, 0)(flat)) == np.asarray(flat)).all())  # no shift, no dark border
        self.assertEqual(data.CameraEffects(0, (24, 64), 0, 1.0)(img).size, img.size)
        torch.manual_seed(0)
        plain = data.build_transform({}, train=True)(img)
        torch.manual_seed(0)
        self.assertTrue(torch.equal(plain, data.build_transform({"low_res_prob": 0.0, "blur_prob": 0.0, "jpeg_prob": 0.0}, train=True)(img)))


class LossTests(unittest.TestCase):
    def test_circle(self):
        y = torch.tensor([0, 0, 1, 1])
        good = torch.tensor([[1.0, 0], [1, 0], [-1, 0], [-1, 0]])
        bad = torch.tensor([[1.0, 0], [-1, 0], [1, 0], [-1, 0]], requires_grad=True)
        self.assertLess(float(losses.circle_loss(good, y)), 0.01)
        self.assertGreater(losses.circle_loss(bad, y).item(), 0.5)
        x = torch.randn(4, 8, requires_grad=True)
        losses.circle_loss(x, y).backward()
        self.assertTrue(torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0)
        self.assertEqual(float(losses.circle_loss(x, torch.zeros(4, dtype=torch.long))), 0.0)  # no negative: nothing to learn

    def test_relation_fix_drops_only_what_the_labels_contradict(self):
        t = torch.tensor([[1.0, 0, 0], [0.8, 0.6, 0], [0.99, 0.1, 0], [0, 0, 1.0], [0, 0.1, 1.0]])  # 2 is a look-alike of 0
        y = torch.tensor([0, 0, 1, 2, 2])
        f = torch.nn.functional.normalize(t)
        wrong = losses.teacher_errors(losses._offdiag(f @ f.T), losses._offdiag(y[:, None] == y[None, :]))
        self.assertTrue(wrong[0, 1])  # (0, 2): more similar than the positive (0, 1)
        self.assertEqual(int(wrong[3:].sum()), 0)
        self.assertFalse((wrong & losses._offdiag(y[:, None] == y[None, :])).any())
        student = t.clone().requires_grad_()
        with torch.no_grad():
            student[2] = torch.tensor([0.0, 1.0, 0.0])  # the student tells 0 and 2 apart
        for kind in ("kl", "mse"):
            copied, fixed = losses.relation_loss(student, t, kind), losses.relation_loss(student, t, kind, labels=y)
            self.assertLess(float(fixed), float(copied))
            fixed.backward()
            self.assertTrue(torch.isfinite(student.grad).all())

    def test_each_domain_has_its_own_classifier(self):
        torch.manual_seed(0)
        labels = torch.tensor([0, 1, 5, 6])  # 5 VeRi classes, internal classes 5 and 6
        out = {"feat": torch.randn(4, 8), "proj": torch.randn(4, 16), "logits": torch.randn(4, 5), "logits_int": torch.randn(4, 2)}
        t_feat, t_logits = torch.randn(4, 16), torch.randn(4, 5)
        crit = losses.DistillLoss({"weights": {"embed": 1, "relation": 1, "logit": 1, "id": 1, "triplet": 0, "circle": 1}, "relation_fix": True})
        total, parts = crit(out, labels, t_feat, t_logits, internal_from=5)
        self.assertTrue(np.isfinite(parts["total"]))
        want = (losses.id_loss(out["logits"][:2], labels[:2]) + losses.id_loss(out["logits_int"][2:], labels[2:] - 5)) / 2
        self.assertAlmostEqual(parts["id"], float(want), places=5)
        self.assertAlmostEqual(parts["logit"], float(losses.logit_kd_loss(out["logits"][:2], t_logits[:2])), places=5)

    def test_without_internal_data_the_loss_is_the_old_one(self):
        torch.manual_seed(1)
        y = torch.tensor([0, 0, 1, 1])
        out = {"feat": torch.randn(4, 8), "proj": torch.randn(4, 16), "logits": torch.randn(4, 5)}
        t_feat, t_logits = torch.randn(4, 16), torch.randn(4, 5)
        w = {"embed": 1.0, "relation": 1.0, "logit": 0.5, "id": 0.5, "triplet": 0.5}
        total, parts = losses.DistillLoss({"weights": w})(out, y, t_feat, t_logits)
        want = (losses.relation_loss(out["feat"], t_feat) + 0.5 * losses.logit_kd_loss(out["logits"], t_logits) + 0.5 * losses.id_loss(out["logits"], y)
                + parts["embed"] + 0.5 * parts["triplet"])
        self.assertAlmostEqual(float(total), float(want), places=5)
        self.assertNotIn("circle", parts)


class MetricTests(unittest.TestCase):
    def rows(self, n_vehicles=40, n=6, videos=2):
        return [{"pid": v, "gid": v // 2, "video": f"v{v % 4 // 2 % videos}"} for v in range(n_vehicles) for _ in range(n)]

    def test_known_answers(self):
        rows = self.rows()
        pid = np.array([r["pid"] for r in rows])
        s = internal.scores(np.eye(40)[pid], rows)
        self.assertEqual((s["int_tar1"], s["int_tar1_hard"], s["int_top1"], s["int_top1_hard"]), (1.0, 1.0, 1.0, 1.0))
        s = internal.scores(np.eye(20)[pid // 2], rows)  # sees the model, not the individual
        self.assertEqual((s["int_tar1_hard"], s["int_tar1"]), (0.0, 0.0))
        self.assertLess(s["int_top1_hard"], 0.6)
        noise = internal.scores(np.random.default_rng(0).normal(size=(len(rows), 16)), rows)
        self.assertLess(noise["int_tar1"], 0.05)
        self.assertLess(noise["int_top1"], 0.2)

    def test_too_few_pairs_is_none_and_not_a_number(self):
        rows = [{"pid": p, "gid": p, "video": "v"} for p in (1, 1, 2)]
        s = internal.scores(np.eye(3), rows)
        self.assertIsNone(s["int_tar1"])
        self.assertIsNone(s["int_top1_hard"])


class RunTests(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.veri = make_fake_veri(cls.td / "veri")

    def cfg(self, name="int_osnet_x0_25_e128", **over) -> dict:
        base = {"id": "t", "data.root": str(self.veri), "data.num_workers": 0, "data.internal.root": str(self.root), "data.internal.p": 6,
                "student.pretrained": False, "student.student_input": [64, 64], "train.p": 3, "train.k": 2, "train.epochs": 2,
                "train.batches_per_epoch": 2, "train.warmup_epochs": 1, "eval.every": 1, "eval.batch": 32, "eval.workers": 0,
                "output.dir": str(self.td / "exp"), "output.log_md": str(self.td / "LOG.md")}
        return train.load_config(CONFIGS / f"{name}.yaml", {**base, **over})

    def test_shipped_configs(self):
        for p in sorted(CONFIGS.glob("int_*.yaml")):
            with self.subTest(p.name):
                with self.assertRaisesRegex(SystemExit, "needs data.internal.root"):  # never a silent VeRi-only run
                    train.load_config(p)
                c = train.load_config(p, {"data.internal.root": "/x"})
                self.assertEqual(c["id"], p.stem)
                self.assertEqual(c["student"]["embed_dim"], int(p.stem.rsplit("_e", 1)[1]))
                self.assertEqual(c["data"]["aug"]["color_jitter"]["hue"], 0.0)
                self.assertTrue(c["loss"]["relation_fix"])

    def test_from_build_to_deployed_encoder(self):
        for name in ("int_osnet_x0_25_e128", "int_osnet_ain_x0_5_e256"):
            with self.subTest(name):
                cfg = self.cfg(name, id=name, **({"loss.weights.circle": 1.0} if "ain" in name else {}))
                m = train.run(cfg, teacher=StubTeacher(), stop_after=1)
                self.assertFalse(m["finished"])
                m = train.run(cfg, teacher=StubTeacher(), resume=True)
                out = self.td / "exp" / name
                self.assertTrue(m["finished"])
                self.assertEqual(m["internal"]["select"], "int_tar1")
                for k in ("mAP", "int_tar1", "int_top1"):
                    self.assertIsInstance(m["best"][k], float)
                log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
                self.assertEqual("circle" in json.dumps(log[-1]), "ain" in name)
                model, _ = load_student(out / "best.pth")
                self.assertEqual(model.feat_dim, int(name.rsplit("_e", 1)[1]))
                with mock.patch.dict(os.environ, {"REID_WEIGHTS": str(out / "best.pth"), "REID_DEVICE": "cpu"}):
                    from encoders import student

                    f = student.encode([np.full((60, 90, 3), 90, np.uint8), np.zeros((50, 50, 3), np.uint8)])
                self.assertEqual(f.shape, (2, model.feat_dim))
                r = internal.main(["--root", str(self.root), "--checkpoint", str(out / "best.pth")])
                self.assertAlmostEqual(r["int_top1"], m["best"]["int_top1"], places=6)
        self.assertIn("internal TAR@FAR1%", (self.td / "LOG.md").read_text())
        lines = compare.table(self.td / "exp").splitlines()
        self.assertTrue(lines[0].endswith("| look-alike TAR@FAR1% | internal top-1 |"))
        self.assertEqual({line.count("|") for line in lines}, {len(compare.HEADER) + 4})

    def test_unusable_validation_split_stops_at_the_start(self):
        with self.assertRaisesRegex(SystemExit, "too few pairs for eval.select"):
            with mock.patch.object(train, "scores", return_value={"int_tar1": None, "int_pairs": [1, 1, 0]}):
                train.run(self.cfg(id="novals"), teacher=StubTeacher())
        with self.assertRaisesRegex(SystemExit, "data.internal"):
            train.run(self.cfg(id="noroot", **{"data.internal.root": str(self.td / "nothing")}), teacher=StubTeacher())

    def test_a_run_from_before_these_keys_can_be_resumed(self):
        cfg = train.load_config(CONFIGS.parent / "osnet_x0_25_e128.yaml", {
            k: v for k, v in {"id": "old", "data.root": str(self.veri), "data.num_workers": 0, "student.pretrained": False, "student.student_input": [64, 32],
                              "train.p": 3, "train.k": 2, "train.epochs": 2, "train.batches_per_epoch": 1, "train.warmup_epochs": 1, "eval.every": 0,
                              "output.dir": str(self.td / "exp"), "output.log_md": None}.items()})
        train.run(cfg, teacher=StubTeacher(), stop_after=1)
        path = self.td / "exp" / "old" / "config.yaml"
        old = yaml.safe_load(path.read_text())
        del old["data"]["internal"], old["loss"]["relation_fix"], old["loss"]["circle_margin"], old["data"]["aug"]["jpeg_prob"]
        path.write_text(yaml.safe_dump(old))
        last = path.parent / "last.pth"
        ck = torch.load(last, weights_only=False)
        del ck["student_config"]["num_internal"], ck["student_config"]["internal_scale"]
        torch.save(ck, last)
        self.assertTrue(train.run(cfg, teacher=StubTeacher(), resume=True)["finished"])


if __name__ == "__main__":
    unittest.main()
