"""Teacher whose classifier rows follow a PERMUTED order (neither string nor numeric) and one extra pid the teacher never saw."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from distill import check_data, check_labels, train
from distill.data import VeRiDataset, build_transform, check_label_count, load_label_map
from distill.models import load_student
from distill.tests.test_train import tiny

N_ROWS = 24  # teacher rows = pids 1..24; pid 25 is the extra one
EXTRA = 25
PERM = np.random.default_rng(3).permutation(N_ROWS)  # PERM[pid - 1] = the teacher row of pid


def colour(pid: int) -> tuple[int, int]:
    """(R, G) centre of a pid; the extra pid sits 6 R-levels from pid 7 (a look-alike): its images land on pid 7's row."""
    if pid == EXTRA:
        return colour(7)[0] + 6, colour(7)[1]
    return 20 * ((pid - 1) // 5) + 10, 40 * ((pid - 1) % 5) + 20


def make_tree(root) -> Path:
    root = Path(root)
    rng = np.random.default_rng(0)
    for split, pids, n in (("image_train", range(1, EXTRA + 1), 2), ("image_query", (1, 2, 3), 1), ("image_test", (1, 2, 3), 2)):
        (root / split).mkdir(parents=True)
        for pid in pids:
            r, g = colour(pid)
            for cam in (1, 2, 3):
                for j in range(n):
                    arr = np.clip(np.array([r, g, 60]) + rng.integers(-1, 2, size=(32, 32, 3)), 0, 255).astype(np.uint8)
                    Image.fromarray(arr).save(root / split / f"{pid:04d}_c{cam:03d}_{1000 * cam + j:08d}_0.jpg", quality=95)
    return root


class PermutedTeacher(nn.Module):
    """Interface of distill.teacher.Teacher. Row PERM[pid-1] fires for the colour of `pid` (pids 1..24)."""

    def __init__(self):
        super().__init__()
        centres = torch.zeros(N_ROWS, 2)
        for pid in range(1, N_ROWS + 1):
            centres[PERM[pid - 1]] = torch.tensor(colour(pid), dtype=torch.float32)
        self.register_buffer("centres", centres)
        self.register_buffer("proj", torch.randn(2, 16, generator=torch.Generator().manual_seed(0)))
        self.feat_dim, self.num_classes, self.scale = 16, N_ROWS, 64.0

    def train(self, mode: bool = True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, x):
        m = x.mean(dim=(2, 3))[:, :2]
        return m @ self.proj, -(m[:, None, :] - self.centres[None]).abs().sum(2)


class LabelMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = make_tree(Path(cls.tmp.name) / "veri")
        cls.map_path = Path(cls.tmp.name) / "label_map.json"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _labels(self, *extra, teacher=None):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = check_labels.main(["--data-root", str(self.root), "--n", "200", "--batch", "7", *extra], teacher=teacher or PermutedTeacher())
        return code, buf.getvalue()

    def _write_map(self):
        code, out = self._labels("--write-map", str(self.map_path))
        self.assertEqual(code, 0, out)
        return out

    def test_write_map_finds_the_permutation_and_resolves_the_collision(self):
        # default flags: no string / numeric order explains the permuted rows, but every class is recognised
        code, out = self._labels()
        self.assertEqual(code, 1)
        self.assertIn("USABLE", out)
        self.assertIn("--write-map experiments/label_map.json", out)
        self.assertIn("mean purity 1.000", out)
        out = self._write_map()
        self.assertIn(f"collision at row {PERM[6]}", out)
        self.assertIn(f"keep pid 7", out)
        self.assertIn(f"EXTRA pid {EXTRA}", out)
        lm = json.loads(self.map_path.read_text())
        self.assertEqual({int(k): v for k, v in lm["pid_to_row"].items()}, {pid: int(PERM[pid - 1]) for pid in range(1, N_ROWS + 1)})
        self.assertEqual((lm["excluded_pids"], lm["n_rows"]), ([EXTRA], N_ROWS))
        self.assertEqual(lm["mean_purity"], 1.0)
        self.assertIn("n", lm)
        self.assertIn("teacher_weights_sha256", lm)

    def test_applying_the_map_gives_accuracy_one(self):
        self._write_map()
        code, out = self._labels("--label-map", str(self.map_path))
        self.assertEqual(code, 0)
        self.assertIn("top-1 accuracy: 1.000", out)
        self.assertIn("classes: ours 24, teacher 24", out)
        self.assertIn("label map confirmed: accuracy 1.000, 24 classes, injective", out)
        for misleading in ("hypotheses", "USABLE", "--write-map", "BEST HYPOTHESIS", "exclude_pids"):  # order tests do not apply to labels that are rows already
            self.assertNotIn(misleading, out)

    def test_build_map_does_not_guess(self):
        def row(pid, r, purity=1.0, logit=10.0):
            return {"pid": pid, "modal_row": r, "purity": purity, "mean_row_logit": logit}

        two = [row(1, 0), row(2, 0), row(3, 1), row(4, 1), row(5, 2)]  # two collisions, 3 rows
        m, lines = check_labels.build_map(two, 3)
        self.assertIsNone(m)
        self.assertIn("nothing is guessed", lines[-1])
        self.assertIn("collision at row 0", "\n".join(lines))
        self.assertIn("collision at row 1", "\n".join(lines))
        m, lines = check_labels.build_map([row(1, 0), row(2, 1, purity=0.3), row(3, 1, purity=0.3)], 2)  # low purity
        self.assertIsNone(m)
        self.assertIn("mean purity", lines[-1])
        m, lines = check_labels.build_map([row(1, 0), row(2, 2)], 4)  # unmapped rows, no extra pid
        self.assertIsNone(m)
        m, _ = check_labels.build_map([row(1, 1), row(2, 0)], 2)  # a pure permutation: nothing to exclude
        self.assertEqual((m["pid_to_row"], m["excluded_pids"]), ({"1": 1, "2": 0}, []))
        m, lines = check_labels.build_map([row(7, 0, logit=50.0), row(9, 0, logit=20.0), row(8, 1)], 2)
        self.assertEqual(m["excluded_pids"], [9])
        self.assertIn("margin 30.0", "\n".join(lines))

    def test_low_margin_warns_and_force_extra_pid_swaps(self):
        def row(pid, r, logit):
            return {"pid": pid, "modal_row": r, "purity": 1.0, "mean_row_logit": logit}

        table = [row(7, 0, 50.0), row(9, 0, 49.7), row(8, 1, 40.0)]
        m, lines = check_labels.build_map(table, 2)
        text = "\n".join(lines)
        self.assertEqual(m["excluded_pids"], [9])
        self.assertIn("WARNING", text)
        self.assertIn("NOT reliable", text)
        self.assertIn("pid 7 and pid 9", text)
        self.assertIn("--force-extra-pid 7", text)
        m, lines = check_labels.build_map(table, 2, force_extra=7)
        self.assertEqual((m["excluded_pids"], m["pid_to_row"]), ([7], {"9": 0, "8": 1}))
        self.assertIn("FORCED", "\n".join(lines))
        self.assertNotIn("WARNING", "\n".join(lines))
        m, _ = check_labels.build_map(table, 2, force_extra=9)  # forcing the one that is extra anyway
        self.assertEqual(m["excluded_pids"], [9])
        m, lines = check_labels.build_map(table, 2, force_extra=8)  # not a colliding pid
        self.assertIsNone(m)
        self.assertIn("not one of the colliding pids [7, 9]", lines[-1])
        _, lines = check_labels.build_map([row(7, 0, 50.0), row(9, 0, 20.0), row(8, 1, 40.0)], 2)
        self.assertNotIn("WARNING", "\n".join(lines))  # a clear margin: no warning

    def test_force_extra_pid_on_the_cli(self):
        code, out = self._labels("--write-map", str(self.map_path), "--force-extra-pid", "7")
        self.assertEqual(code, 0, out)
        self.assertIn("FORCED", out)
        lm = json.loads(self.map_path.read_text())
        self.assertEqual(lm["excluded_pids"], [7])
        self.assertEqual(lm["pid_to_row"][str(EXTRA)], int(PERM[6]))  # the extra pid now owns pid 7's row
        self.assertNotIn("7", lm["pid_to_row"])
        code, out = self._labels("--write-map", str(self.map_path), "--force-extra-pid", "3")
        self.assertEqual(code, 1)
        self.assertIn("not one of the colliding pids", out)

    def test_dataset_with_the_map(self):
        self._write_map()
        ds = VeRiDataset(self.root, "train", build_transform(train=False), label_map=self.map_path)
        self.assertEqual((ds.num_classes, ds.dropped_images, len(ds)), (N_ROWS, 6, N_ROWS * 6))
        self.assertEqual(sorted(set(ds.labels)), list(range(N_ROWS)))
        self.assertEqual(ds.labels[ds.pids.index(7)], int(PERM[6]))  # labels ARE the teacher rows
        self.assertNotIn(EXTRA, ds.pids)
        check_label_count(ds, N_ROWS)
        with self.assertRaises(ValueError) as ctx:
            check_label_count(ds, 575)
        self.assertIn("another teacher", str(ctx.exception))
        q = VeRiDataset(self.root, "query", label_map=self.map_path)  # query / test untouched
        self.assertEqual(q.labels, q.pids)
        lm = load_label_map(self.map_path)
        lm["excluded_pids"] = []  # pid 25 now neither mapped nor excluded
        with self.assertRaises(ValueError) as ctx:
            VeRiDataset(self.root, "train", label_map=lm)
        self.assertIn("neither mapped nor excluded", str(ctx.exception))
        bad = Path(self.tmp.name) / "bad.json"
        bad.write_text(json.dumps({"pid_to_row": {"1": 0, "2": 0}, "excluded_pids": [], "n_rows": 2}))
        with self.assertRaises(ValueError):
            load_label_map(bad)

    def test_check_data_previews_the_map(self):
        self._write_map()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = check_data.main(["--data-root", str(self.root), "--label-map", str(self.map_path), "--n-decode", "10"])
        self.assertEqual(code, 0, buf.getvalue())
        self.assertIn(f"excluded pids [{EXTRA}], 6 train images dropped", buf.getvalue())

    def test_train_with_the_map_uses_logit_kd_and_records_it(self):
        self._write_map()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as ctx:  # without the map: 25 identities against 24 rows
                train.run(tiny(tmp, self.root), teacher=PermutedTeacher())
            self.assertIn("25 identities but the teacher has 24", str(ctx.exception))
            cfg = tiny(tmp, self.root, **{"data.label_map": str(self.map_path), "train.epochs": 1, "train.warmup_epochs": 0, "train.batches_per_epoch": 1,
                                          "train.p": 4, "train.k": 2})
            self.assertGreater(cfg["loss"]["weights"]["logit"], 0)
            m = train.run(cfg, teacher=PermutedTeacher())  # the sanity guard (min accuracy 0.5) passes: labels are the teacher rows
            self.assertEqual(m["label_map"]["dropped_images"], 6)
            self.assertEqual(m["label_map"]["excluded_pids"], [EXTRA])
            self.assertEqual(len(m["label_map"]["sha256"]), 64)
            self.assertEqual(m["student"]["num_classes"], N_ROWS)
            entry = json.loads((Path(tmp) / "exp" / "t" / "log.jsonl").read_text())
            self.assertTrue(np.isfinite(entry["loss"]["logit"]) and entry["loss"]["logit"] > 0)
            self.assertEqual(load_student(Path(tmp) / "exp" / "t" / "last.pth")[0].student_config["num_classes"], N_ROWS)
            with self.assertRaises(SystemExit) as ctx:
                train.run(tiny(tmp, self.root, **{"data.label_map": "/nonexistent/map.json", "output.overwrite": True}), teacher=PermutedTeacher())
            self.assertIn("does not exist", str(ctx.exception))
            # a map made for another copy: a train pid it does not know
            lm = json.loads(self.map_path.read_text())
            del lm["pid_to_row"]["3"]
            other = Path(tmp) / "other.json"
            other.write_text(json.dumps(lm))
            with self.assertRaises(SystemExit) as ctx:
                train.run(tiny(tmp, self.root, **{"data.label_map": str(other), "output.overwrite": True}), teacher=PermutedTeacher())
            self.assertIn("neither mapped nor excluded", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
