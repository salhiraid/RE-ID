"""distill.sweep: plan, dry run, skip / lock / resume decisions, status file, GPU gate, retry / OOM requeue, max-hours, signals, top-N full evaluation, and a
real tiny end-to-end (2 runs through distill.train with the stub teacher). The scheduler tests use distill/tests/fake_cmd.py as the train command."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from distill import compare, preflight, sweep, train
from distill.tests.helpers import LABELS, make_fake_veri

ROOT = Path(__file__).resolve().parents[2]
FAKE = f"{sys.executable} {Path(__file__).with_name('fake_cmd.py')}"
SWEEP_YAML = ROOT / "configs" / "distill" / "sweep.yaml"
O = ["osnet_x0_5_e128", "osnet_x0_5_e256", "osnet_x0_5_e64", "osnet_x0_25_e128", "osnet_x0_25_e64", "osnet_x0_75_e128", "osnet_x0_75_e256", "osnet_x1_0_e128", "osnet_x1_0_e256",
     "osnet_x0_5_e128__s1", "osnet_x0_5_e128__s2"]  # the seed repeats of the baseline run right after the width / embedding grid
B = "osnet_x0_5_e128__"
O += [B + t for t in ("hard_only", "distill_only", "no_logit", "no_relation", "no_embed", "embed_only", "relation_only", "logit_only", "all_x2", "id1_tri1", "no_triplet", "no_id",
                      "embed_l2", "relation_mse", "relation_temp0.05", "relation_temp0.2", "logit_temp2", "logit_temp8", "smoothing_torch",
                      "in256x256", "in224x112", "in128x64", "in64x32",
                      "lr0.1", "lr0.02", "adamw_3e-4", "adamw_1e-3", "wd1e-4", "wd1e-3", "pk8x8", "pk32x4", "grad_clip1", "epochs30", "epochs120", "no_amp",
                      "no_erase", "no_flip", "color_jitter", "scratch", "teacher_amp")]
EXPECTED = O + ["resnet18_e128", "resnet18_e256", "mobilenetv3_e128", "mobilenetv3_e256", "efficientnet_b0_e128", "efficientnet_b0_e256"]
STAGES = ["O1"] * 11 + ["O2"] * 19 + ["O3"] * 4 + ["O4"] * 12 + ["O5"] * 5 + ["A"] * 6


def sets(job) -> dict:
    return dict(job.sets)


class PlanTests(unittest.TestCase):
    def test_stages_ids_and_overrides(self):
        jobs = sweep.build_plan(SWEEP_YAML, ROOT, "/tmp/exp", 60, "/tmp/lm.json")
        self.assertEqual([j.id for j in jobs], EXPECTED)
        self.assertEqual([j.stage for j in jobs], STAGES)  # file order = priority: the OSNet grid first, the other families last
        by = {j.id: j for j in jobs}
        s = sets(by[B + "hard_only"])
        self.assertEqual([s[f"loss.weights.{k}"] for k in ("embed", "relation", "logit", "id", "triplet")], [0, 0, 0, 1.0, 1.0])
        self.assertEqual(sets(by[B + "distill_only"])["loss.weights.id"], 0)
        self.assertEqual(sets(by[B + "all_x2"])["loss.weights.relation"], 2.0)
        self.assertEqual(sets(by[B + "in64x32"])["student.student_input"], [64, 32])
        self.assertEqual((sets(by["osnet_x0_75_e256"])["student.backbone"], sets(by["osnet_x0_75_e256"])["student.embed_dim"]), ("osnet_x0_75", 256))
        for j in jobs:  # every plan entry is a valid train config; the sweep keys are present
            cfg = train.load_config(j.base, dict(j.sets))
            self.assertEqual((cfg["id"], cfg["data"]["label_map"], cfg["output"]["dir"]), (j.id, "/tmp/lm.json", "/tmp/exp"))
            self.assertEqual(cfg["train"]["epochs"], j.epochs)
            self.assertEqual((cfg["student"]["embed_dim"] is not None), True)
        e64 = train.load_config(by["osnet_x0_25_e64"].base, dict(by["osnet_x0_25_e64"].sets))
        self.assertEqual((e64["student"]["backbone"], e64["student"]["embed_dim"]), ("osnet_x0_25", 64))
        cfgs = {j.id: train.load_config(j.base, dict(j.sets)) for j in jobs}
        self.assertEqual(cfgs[B + "adamw_3e-4"]["train"]["optimizer"], "adamw")
        self.assertEqual((cfgs[B + "pk32x4"]["train"]["p"], cfgs[B + "pk32x4"]["train"]["k"]), (32, 4))
        self.assertEqual(cfgs[B + "no_amp"]["train"]["amp"], False)
        self.assertEqual(cfgs[B + "teacher_amp"]["train"]["teacher_amp"], True)
        self.assertEqual((cfgs[B + "no_erase"]["data"]["aug"]["erase_prob"], cfgs[B + "no_flip"]["data"]["aug"]["flip_prob"]), (0, 0))
        self.assertEqual(cfgs[B + "color_jitter"]["data"]["aug"]["color_jitter"]["prob"], 0.5)
        self.assertEqual((cfgs[B + "relation_temp0.05"]["loss"]["relation_temp"], cfgs[B + "smoothing_torch"]["loss"]["smoothing"], cfgs[B + "embed_l2"]["loss"]["embed_kind"]),
                         (0.05, "torch", "l2"))
        self.assertEqual((cfgs[B + "s1"]["seed"], cfgs[B + "s2"]["seed"], cfgs["osnet_x0_5_e128"]["seed"]), (1, 2, 0))

    def test_meta_and_fixed_epochs(self):
        jobs = {j.id: j for j in sweep.build_plan(SWEEP_YAML, ROOT, "/tmp/e", 60, "/tmp/l")}
        base = jobs["osnet_x0_5_e128"].meta
        self.assertEqual({k: base[k] for k in ("stage", "axis", "value", "baseline", "config_id", "seed")}, {"stage": "O1", "axis": "width_embed", "value": "x0.5 e128", "baseline": True,
                                                                                                           "config_id": "osnet_x0_5_e128", "seed": 0})
        self.assertEqual(jobs[B + "s2"].meta["config_id"], "osnet_x0_5_e128")
        self.assertEqual((jobs[B + "s2"].meta["axis"], jobs[B + "s2"].meta["seed"], jobs[B + "s2"].meta["baseline"]), ("seed", 2, False))
        self.assertEqual(jobs[B + "hard_only"].meta["axis"], "loss")
        for n, w in (("epochs30", 3), ("epochs120", 5)):  # fixed: --epochs 60 / 7 / --set train.epochs do not apply, warmup follows the fixed value
            for epochs, cli in ((60, ()), (7, (("train.epochs", 99),))):
                j = {j.id: j for j in sweep.build_plan(SWEEP_YAML, ROOT, "/tmp/e", epochs, "/tmp/l", cli_sets=cli)}[B + n]
                self.assertEqual((sets(j)["train.epochs"], sets(j)["train.warmup_epochs"], j.epochs), (int(n[6:]), w, int(n[6:])))
        other = {j.id: j for j in sweep.build_plan(SWEEP_YAML, ROOT, "/tmp/e", 20, "/tmp/l")}[B + "lr0.1"]
        self.assertEqual((other.epochs, sets(other)["train.warmup_epochs"]), (20, 2))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "s.yaml"
            p.write_text("runs:\n  - {id: a, stage: A, base: osnet_x0_25_e128, fixed: [train.epochs]}\n")
            with self.assertRaises(SystemExit):  # fixed key without a value
                sweep.build_plan(p, ROOT, td, 60, "lm")

    def test_seed_stage_prefix_and_max_runs(self):
        jobs = sweep.build_plan(SWEEP_YAML, ROOT, "/tmp/e", 60, "/tmp/l", seed=3)
        self.assertEqual(len(jobs), 55)  # the two yaml runs that set a seed are dropped
        self.assertTrue(all(j.id.endswith("__s3") and sets(j)["seed"] == 3 and j.meta["seed"] == 3 for j in jobs))
        self.assertEqual(jobs[0].id, "osnet_x0_5_e128__s3")
        self.assertEqual(jobs[0].meta["config_id"], "osnet_x0_5_e128")
        self.assertEqual({j.stage for j in sweep.build_plan(SWEEP_YAML, ROOT, "/tmp/e", 60, "/tmp/l", stages=["O"])}, {"O1", "O2", "O3", "O4", "O5"})
        self.assertEqual([j.id for j in sweep.build_plan(SWEEP_YAML, ROOT, "/tmp/e", 60, "/tmp/l", stages=["A", "O3"])], [B + t for t in ("in256x256", "in224x112", "in128x64", "in64x32")]
                         + EXPECTED[-6:])
        self.assertEqual([j.id for j in sweep.build_plan(SWEEP_YAML, ROOT, "/tmp/e", 60, "/tmp/l", max_runs=3)], EXPECTED[:3])
        self.assertEqual([j.id for j in sweep.build_plan(SWEEP_YAML, ROOT, "/tmp/e", 60, "/tmp/l", stages=["O2"], max_runs=2)], [B + "hard_only", B + "distill_only"])

    def test_filters(self):
        for n, w in ((120, 5), (60, 5), (20, 2), (9, 0), (2, 0), (1, 0)):
            j = sweep.build_plan(SWEEP_YAML, ROOT, "/tmp/e", n, "/tmp/l", only=["resnet18_e128"])[0]
            self.assertEqual((sets(j)["train.epochs"], sets(j)["train.warmup_epochs"]), (n, w))
        jobs = sweep.build_plan(SWEEP_YAML, ROOT, "/tmp/e", 60, "/tmp/l", stages=["O3", "O5"], cli_sets=[("data.num_workers", 2)])
        self.assertEqual(len(jobs), 9)
        self.assertTrue(all(sets(j)["data.num_workers"] == 2 for j in jobs))
        self.assertEqual([j.id for j in sweep.build_plan(SWEEP_YAML, ROOT, "/tmp/e", 60, "/tmp/l", stages=["A"], only=["efficientnet_b0_e256", "resnet18_e128"])],
                         ["resnet18_e128", "efficientnet_b0_e256"])
        for bad in (dict(stages=["Z"]), dict(only=["nope"]), dict(stages=["O3"], only=["resnet18_e128"])):
            with self.subTest(bad), self.assertRaises(SystemExit):
                sweep.build_plan(SWEEP_YAML, ROOT, "/tmp/e", 60, "/tmp/l", **bad)

    def test_pretrained_discovery(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "configs").symlink_to(ROOT / "configs")
            (root / "models" / "pretrained").mkdir(parents=True)
            (root / "models" / "osnet_x0_5_imagenet.pth").write_text("x")
            (root / "models" / "resnet18_imagenet.pth").write_text("x")
            (root / "models" / "pretrained" / "resnet18.pth").write_text("x")  # wins over models/<backbone>_imagenet.pth
            (root / "models" / "osnet_x0_75_imagenet.pth").write_text("x")
            by = {j.id: j for j in sweep.build_plan(SWEEP_YAML, root, root / "exp", 60, "lm.json")}
            self.assertEqual(sets(by["osnet_x0_5_e256"])["student.pretrained_path"], str((root / "models" / "osnet_x0_5_imagenet.pth").resolve()))
            self.assertNotIn("student.pretrained", sets(by["osnet_x0_5_e256"]))
            self.assertEqual(sets(by["osnet_x0_5_e256"])["data.label_map"], str(root / "lm.json"))
            self.assertIn("imagenet (models/osnet_x0_5_imagenet.pth)", by["osnet_x0_5_e256"].init)
            self.assertEqual(sets(by["resnet18_e128"])["student.pretrained_path"], str((root / "models" / "pretrained" / "resnet18.pth").resolve()))
            self.assertEqual(sets(by["osnet_x0_75_e128"])["student.pretrained_path"], str((root / "models" / "osnet_x0_75_imagenet.pth").resolve()))  # the backbone of the run
            for missing in ("mobilenetv3_e128", "efficientnet_b0_e256", "osnet_x0_25_e128"):  # no file: the run is skipped, never a download
                self.assertEqual(sets(by[missing])["student.pretrained"], False)
                self.assertNotIn("student.pretrained_path", sets(by[missing]))
                self.assertIn("no weights file (expected models/pretrained/", by[missing].skip)
                self.assertEqual(by[missing].init, "none (skipped: no weights file)")
            self.assertEqual(by["osnet_x0_5_e256"].skip, "")
            self.assertEqual(by[B + "scratch"].skip, "")  # init: scratch never needs a file
            with_scratch = {j.id: j for j in sweep.build_plan(SWEEP_YAML, root, root / "exp", 60, "lm.json", allow_scratch=True)}  # --allow-scratch: random weights, loudly labelled
            self.assertEqual((with_scratch["osnet_x0_25_e128"].skip, with_scratch["osnet_x0_25_e128"].init), ("", "scratch (no weights file)"))
            scratch = by[B + "scratch"]  # the file exists, but this run never uses it
            self.assertEqual((sets(scratch)["student.pretrained"], "student.pretrained_path" in sets(scratch), scratch.init), (False, False, "scratch"))

    def test_bad_sweep_files(self):
        with tempfile.TemporaryDirectory() as td:
            for text in ("runs: []", "runs:\n  - {id: a, stage: A}", "runs:\n  - {id: a, stage: A, base: osnet_x0_25_e128, nope: 1}",
                         "runs:\n  - {id: a, stage: A, base: osnet_x0_25_e128}\n  - {id: a, stage: B, base: osnet_x0_25_e128}",
                         "runs:\n  - {id: a, stage: A, base: osnet_x0_25_e128, set: {loss.weights.bogus: 1}}"):
                p = Path(td) / "s.yaml"
                p.write_text(text)
                with self.assertRaises(SystemExit, msg=text):
                    sweep.build_plan(p, ROOT, td, 60, "lm")

    def test_set_arg_and_runs_id(self):
        self.assertEqual(sweep.set_arg("id", "osnet_x0_5_e128"), "id=osnet_x0_5_e128")
        self.assertEqual(sweep.set_arg("student.pretrained", False), "student.pretrained=false")
        self.assertEqual(sweep.set_arg("student.student_input", [128, 64]), "student.student_input=[128, 64]")
        self.assertEqual(sweep.set_arg("x", "true"), 'x="true"')  # a string that YAML would read as a bool stays a string
        e = ROOT / "experiments"  # a command without output.dir writes into the repo's experiments/
        manual = "python -m distill.train --config configs/distill/osnet_x0_5_e128.yaml --set train.epochs=120 --device cuda"
        self.assertTrue(sweep.runs_id(manual, "osnet_x0_5_e128", e))
        self.assertFalse(sweep.runs_id(manual, "osnet_x0_5_e128", e / "sweep"))  # a manual run in experiments/ is not a run of the sweep folder
        self.assertFalse(sweep.runs_id(manual, "osnet_x0_5_e128__hard_only", e))
        self.assertFalse(sweep.runs_id(manual, "osnet_x0_5_e256", e))
        self.assertTrue(sweep.runs_id("/v/bin/python -m distill.train --config /r/c/base.yaml --set id=foo --set a=1 --set output.dir=/x/y", "foo", "/x/y"))
        self.assertFalse(sweep.runs_id("python -m distill.train --config configs/distill/foo.yaml --set id=bar", "foo", e))
        self.assertFalse(sweep.runs_id("python -m distill.eval_veri --config foo.yaml --set id=foo", "foo", e))


class SchedulerCase(unittest.TestCase):
    """A temp dir with experiments/, logs/, a fake nvidia-smi (all GPUs free) and the fake train / full_eval command."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        t = Path(self.td.name)
        self.exp, self.logs, self.ctl = t / "exp", t / "logs", t / "ctl"
        self.ctl.mkdir()
        (t / "bin").mkdir()
        self.smi = t / "smi.txt"
        self.smi.write_text("99999\n99999\n")
        script = t / "bin" / "nvidia-smi"
        script.write_text('#!/bin/sh\nawk \'{print NR-1 ", " $1}\' "$FAKE_SMI"\n')  # line N of the file = free MiB of GPU N-1 (a non-number = [N/A])
        script.chmod(0o755)
        self.lm = t / "label_map.json"
        self.lm.write_text("{}")
        self.env = {"PATH": f"{t / 'bin'}:{os.environ['PATH']}", "FAKE_SMI": str(self.smi), "FAKE_CTL": str(self.ctl)}
        mock.patch.dict(os.environ, self.env).start()
        self.ps = []
        mock.patch.object(sweep, "ps_lines", lambda: list(self.ps)).start()
        self.addCleanup(mock.patch.stopall)
        self.addCleanup(self.td.cleanup)
        self.yaml = self.write_yaml("abcd")

    def write_yaml(self, ids, base="osnet_x0_25_e128") -> Path:
        p = Path(self.td.name) / "sweep.yaml"
        p.write_text("runs:\n" + "".join(f"  - {{id: {i}, stage: A, base: {base}}}\n" for i in ids))
        return p

    scratch = True  # --allow-scratch: the tests have no pretrained weights files
    preflight = False  # the scheduler tests run without the preflight; PreflightTests switch it on

    def args(self, *extra) -> list[str]:
        return [*([] if self.preflight else ["--no-preflight"]), "--sweep", str(self.yaml), "--experiments", str(self.exp), "--logs", str(self.logs), "--label-map", str(self.lm), "--train-cmd", FAKE,
                "--full-eval-cmd", FAKE, "--shared-dir", str(Path(self.td.name) / "shared"), *(["--allow-scratch"] if self.scratch else []), "--poll-seconds", "0.05", "--refresh-seconds", "0.2", "--epochs", "4", "--gpus", "0", *extra]

    def go(self, *extra) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = sweep.main(self.args(*extra))
        return code, buf.getvalue()

    def all_calls(self) -> list[dict]:
        p = self.ctl / "calls.jsonl"
        return list(map(json.loads, p.read_text().splitlines())) if p.is_file() else []

    def calls(self, kind="train") -> list[dict]:  # the real runs (not the preflight ones)
        return [c for c in self.all_calls() if c["kind"] == kind and not c["id"].startswith("_preflight__")]

    def pcalls(self) -> list[dict]:
        return [c for c in self.all_calls() if c["id"].startswith("_preflight__")]

    def status(self) -> dict[str, list[str]]:
        text = (self.exp / "sweep_status.md").read_text()
        rows = text.split("## Runs")[-1].splitlines()
        return {r.split(" | ")[0].strip("| "): [c.strip() for c in r.strip("|").split("|")] for r in rows if r.startswith("| ") and not r.startswith(("| id", "| ---"))}

    def mode(self, id_, mode):
        (self.ctl / f"{id_}.mode").write_text(mode)


class DecisionTests(SchedulerCase):
    def test_plain_run_status_and_compare(self):
        code, out = self.go()
        self.assertEqual(code, 0, out)
        st = self.status()
        self.assertEqual(list(st), list("abcd"))
        for id_, row in st.items():
            self.assertEqual((row[1], row[2], row[3], row[4]), ("A", "done", "0", "4/4"), row)
            self.assertEqual(row[5], "50.0")  # best mAP so far, percent
            self.assertEqual(row[7], "scratch (no weights file)")
        calls = self.calls()
        self.assertEqual([c["id"] for c in calls], list("abcd"))
        self.assertTrue(all(c["gpu"] == "0" and c["device"] == "cuda" and not c["resume"] for c in calls))
        self.assertIn("output.overwrite=true", calls[0]["argv"])
        self.assertTrue((self.exp / "compare.md").is_file())
        self.assertEqual(len((self.exp / "compare.md").read_text().splitlines()), 2 + 4)
        text = (self.exp / "sweep_status.md").read_text()
        self.assertIn("-m distill.sweep", text)  # the launch command at the top
        self.assertIn("--epochs 4", text.split("| id |")[0])
        self.assertFalse(list(self.exp.glob("*.tmp")))
        self.assertFalse(list(self.exp.glob("*/.running")))
        self.assertTrue((self.logs / "a.log").is_file())

    def test_meta_written(self):
        self.yaml.write_text("runs:\n  - {id: a, stage: O1, base: osnet_x0_25_e128, axis: width_embed, value: x, baseline: true}\n")
        self.go()
        meta = json.loads((self.exp / "a" / "sweep_meta.json").read_text())
        self.assertEqual({k: meta[k] for k in ("stage", "axis", "value", "baseline", "config_id", "seed")}, {"stage": "O1", "axis": "width_embed", "value": "x", "baseline": True,
                                                                                                           "config_id": "a", "seed": 0})

    def test_finished_is_skipped(self):
        (self.exp / "a").mkdir(parents=True)
        (self.exp / "a" / "metrics.json").write_text(json.dumps({"id": "a", "student": {"backbone": "x"}, "input_size": [1, 1], "epochs_done": 4, "epochs": 4, "finished": True}))
        self.assertEqual(self.go("--only", "a", "b")[0], 0)
        self.assertEqual([c["id"] for c in self.calls()], ["b"])
        self.assertEqual(self.status()["a"][2], "done")
        self.assertIn("finished before", self.status()["a"][-1])

    def test_lock_and_processes(self):
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        alive = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)  # distill.train"])
        self.addCleanup(alive.kill)
        reused = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])  # a live pid that is NOT a distill process (pid reuse after a reboot)
        self.addCleanup(reused.kill)
        locks = {"a": {"pid": alive.pid, "host": socket.gethostname()},  # live
                 "e": {"pid": reused.pid, "host": socket.gethostname()},  # stale: the pid belongs to something else now
                 "b": {"pid": dead.pid, "host": socket.gethostname()},  # stale: pid is gone
                 "c": {"pid": dead.pid, "host": "another-host"}}  # other machine: cannot be checked, trusted
        for id_, info in locks.items():
            (self.exp / id_).mkdir(parents=True)
            (self.exp / id_ / ".running").write_text(json.dumps(info))
        self.ps = [f"python -m distill.train --config configs/distill/osnet_x0_25_e128.yaml --set id=d --set output.dir={self.exp} --device cuda"]
        self.yaml = self.write_yaml("abcde")
        self.assertEqual(self.go()[0], 0)
        st = self.status()
        self.assertEqual([st[i][2] for i in "abcde"], ["running elsewhere: skipped", "done", "running elsewhere: skipped", "running elsewhere: skipped", "done"])
        self.assertEqual([c["id"] for c in self.calls()], ["b", "e"])
        self.assertTrue((self.exp / "a" / ".running").is_file())  # somebody else's lock is not removed
        self.assertFalse((self.exp / "b" / ".running").exists())
        self.assertFalse((self.exp / "d").exists())  # no empty folder left behind

    def test_manual_run_found_by_ps(self):
        self.yaml = self.write_yaml(["osnet_x0_5_e128", "osnet_x0_5_e128__no_logit"])
        self.ps = [f"/v/bin/python -m distill.train --config configs/distill/osnet_x0_5_e128.yaml --set train.epochs=120 --set output.dir={self.exp} --device cuda"]
        self.go()
        self.assertEqual(self.status()["osnet_x0_5_e128"][2], "running elsewhere: skipped")
        self.assertEqual([c["id"] for c in self.calls()], ["osnet_x0_5_e128__no_logit"])
        self.ps = ["/v/bin/python -m distill.train --config configs/distill/osnet_x0_5_e128.yaml --device cuda"]  # a manual run in experiments/ does not touch experiments/sweep
        self.go("--only", "osnet_x0_5_e128__no_logit")
        self.assertEqual(self.status()["osnet_x0_5_e128__no_logit"][2], "done")

    def test_resume_and_overwrite_decisions(self):
        (self.exp / "a").mkdir(parents=True)
        (self.exp / "a" / "last.pth").write_text("x")
        (self.exp / "a" / "log.jsonl").write_text(json.dumps({"epoch": 1, "eval": None}) + "\n")
        (self.exp / "b").mkdir()
        (self.exp / "b" / "config.yaml").write_text("x: 1")  # crashed in epoch 1: no last.pth -> fresh start over the leftovers
        self.go("--only", "a", "b")
        a, b = self.calls()
        self.assertTrue(a["resume"] and "--resume" in a["argv"] and "--force-resume" not in a["argv"] and "output.overwrite=true" not in a["argv"])
        self.assertFalse(b["resume"])
        self.assertIn("output.overwrite=true", b["argv"])
        self.assertEqual(len((self.exp / "a" / "log.jsonl").read_text().splitlines()), 4)  # epoch 1 was kept, 2-4 added

    def test_dry_run(self):
        (self.exp / "a").mkdir(parents=True)
        (self.exp / "a" / "metrics.json").write_text("{}")
        (self.exp / "b").mkdir()
        (self.exp / "b" / "last.pth").write_text("x")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = sweep.main(self.args("--dry-run"))
        out = buf.getvalue()
        self.assertEqual(code, 0)
        lines = [ln for ln in out.splitlines() if ln.startswith("| ") and ln[2].isdigit()]
        self.assertEqual([ln.split("|")[3].strip() for ln in lines], list("abcd"))
        self.assertIn("| done |", lines[0])
        self.assertIn("resume (epoch 0/4)", lines[1])
        self.assertIn("--set data.label_map=", out)
        self.assertIn("4 runs (A 4); 4 would be trained, 0 skipped for missing weights; 16 epochs in total", out)
        self.assertIn("MISSING PRETRAINED WEIGHT FILES: 4 runs start from RANDOM weights", out)
        self.assertFalse(self.calls() or (self.exp / "sweep_status.md").exists() or (self.logs).exists())  # nothing is run or written
        self.assertFalse((self.exp / "c").exists())


class GateTests(SchedulerCase):
    def test_default_gpus(self):
        self.smi.write_text("1\n2\n3\n")
        self.assertEqual(sweep.default_gpus(), [0, 1, 2])
        with mock.patch.dict(os.environ, {"PATH": str(Path(self.td.name) / "empty")}):
            self.assertEqual(sweep.default_gpus(), [0])
            self.assertIsNone(sweep.gpu_free_mib(0))  # no nvidia-smi: the gate is open

    def test_waits_for_free_memory(self):
        self.yaml = self.write_yaml("ab")
        self.smi.write_text("100\n")
        raised = []

        def free_it():
            time.sleep(0.6)
            raised.append(time.time())
            self.smi.write_text("20000\n")

        th = __import__("threading").Thread(target=free_it)
        th.start()
        self.go("--min-free-mib", "12000")
        th.join()
        self.assertEqual(len(self.calls()), 2)
        self.assertTrue(all(c["t"] >= raised[0] for c in self.calls()), "a run started while the GPU was still busy")

    def test_all_gpus_busy_waits_then_exits_3_without_loss(self):
        self.smi.write_text("100\n")
        code, out = self.go("--min-free-mib", "12000", "--gpu-wait-hours", "0.00005")  # 0.18 s
        self.assertEqual(code, 3, out)
        self.assertEqual({r[2] for r in self.status().values()}, {"not started (all GPUs busy too long)"})  # never "skipped: gpu busy"
        self.assertEqual(self.calls(), [])
        self.assertIn("all GPUs busy since", (self.exp / "sweep_status.md").read_text())
        self.assertFalse(list(self.exp.glob("*/.running")) or list(self.exp.glob("*/metrics.json")))
        self.assertFalse((self.exp / "sweep.lock").exists())
        self.smi.write_text("99999\n")  # rerun when the GPU is free: everything runs
        self.assertEqual(self.go("--min-free-mib", "12000")[0], 0)
        self.assertEqual([c["id"] for c in self.calls()], list("abcd"))

    def test_gpu0_busy_gpu1_free_no_run_is_lost(self):  # the audit repro
        self.smi.write_text("100\n99999\n")
        code, out = self.go("--gpus", "0", "1", "--min-free-mib", "12000")
        self.assertEqual(code, 0, out)
        self.assertEqual([c["id"] for c in self.calls()], list("abcd"))
        self.assertEqual({c["gpu"] for c in self.calls()}, {"1"})  # nothing ever started on the busy GPU 0
        self.assertEqual({r[2] for r in self.status().values()}, {"done"})
        self.assertTrue(all(r[3] == "1" for r in self.status().values()))

    def test_unknown_memory_is_not_free(self):
        self.smi.write_text("[N/A]\n")
        self.assertEqual(sweep.gpu_free_mib(0), -1)
        code, _ = self.go("--min-free-mib", "12000", "--gpu-wait-hours", "0.00005")
        self.assertEqual((code, self.calls()), (3, []))

    def test_gpus_are_validated(self):
        self.smi.write_text("99999\n99999\n")
        for bad in (["--gpus", "5"], ["--gpus", "0", "2"]):
            with self.subTest(bad), self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
                sweep.main(self.args(*bad))
        self.assertEqual(self.calls(), [])
        self.assertFalse(self.exp.exists())

    def test_auto_min_free_from_the_preflight_peak(self):
        self.smi.write_text("20000\n")
        for peak, want in ((30000, 1.3 * 30000 + 1024), (1000, 4096)):
            with self.subTest(peak=peak):
                (self.ctl / "a.peak").write_text(str(peak))
                self.yaml = self.write_yaml("a")
                self.preflight = True
                code, out = self.go("--gpu-wait-hours", "0.00005")  # --min-free-mib auto (default)
                self.assertEqual(code, 3 if want > 20000 else 0, out)
                self.assertIn(f"a GPU needs {int(want)} MiB free", out)
                self.assertIn(f"min free {int(want)} MiB", (self.exp / "sweep_status.md").read_text())
                shutil.rmtree(self.exp, ignore_errors=True)
                self.ctl.joinpath("calls.jsonl").unlink(missing_ok=True)
                self.ctl.joinpath("a.count").unlink(missing_ok=True)
                self.ctl.joinpath("_preflight__a.count").unlink(missing_ok=True)


class AuditFixTests(SchedulerCase):
    def test_shared_files_are_linked_into_the_sweep_folder(self):
        shared = Path(self.td.name) / "shared"
        shared.mkdir()
        (shared / "teacher_reference.json").write_text('{"mAP": 0.8}')
        (shared / "label_map.json").write_text("{}")
        self.go("--only", "a")
        for name in ("teacher_reference.json", "label_map.json"):
            self.assertEqual((self.exp / name).read_text(), (shared / name).read_text())
        buf = io.StringIO()  # the default experiments folder of the sweep is experiments/sweep: manual runs in experiments/ never mix in
        with contextlib.redirect_stdout(buf):
            sweep.main(["--sweep", str(self.yaml), "--dry-run", "--label-map", str(self.lm)])
        self.assertIn(f"experiments folder {ROOT / 'experiments' / 'sweep'}", buf.getvalue())

    def test_exit_139_after_metrics_is_done_and_never_relaunched(self):
        self.yaml = self.write_yaml("ab")
        self.mode("a", "segv")
        code, out = self.go()
        self.assertEqual(code, 0, out)
        self.assertEqual([(c["id"], c["n"]) for c in self.calls()], [("a", 0), ("b", 0)])  # no retry
        st = self.status()
        self.assertEqual(st["a"][2], "done")
        self.assertIn("exit code 139 AFTER metrics.json", st["a"][-1])
        self.assertTrue((self.exp / "a" / "metrics.json").is_file())
        mt = (self.exp / "a" / "metrics.json").stat().st_mtime_ns
        self.go()  # a second sweep run: finished, not started, not overwritten
        self.assertEqual(len(self.calls()), 2)
        self.assertEqual((self.exp / "a" / "metrics.json").stat().st_mtime_ns, mt)

    def test_overwrite_flag_only_on_a_fresh_start(self):
        self.yaml = self.write_yaml("ab")
        (self.exp / "b").mkdir(parents=True)
        (self.exp / "b" / "metrics.json").write_text("{}")  # would be skipped before it gets here; the flag must still not be passed
        self.go("--only", "a")
        self.assertIn("output.overwrite=true", self.calls()[0]["argv"])
        sw = mock.MagicMock(exp=self.exp, train_prefix=["x"], args=mock.MagicMock(device="cuda"))
        job = sweep.build_plan(self.yaml, ROOT, self.exp, 4, str(self.lm), only=["b"], allow_scratch=True)[0]
        self.assertNotIn("output.overwrite=true", sweep.Sweep.train_cmd(sw, job, False))

    def test_two_sweeps_one_folder(self):
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)  # distill.sweep"])
        self.addCleanup(other.kill)
        self.exp.mkdir(parents=True)
        (self.exp / "sweep.lock").write_text(json.dumps({"pid": other.pid, "host": socket.gethostname(), "started": "now"}))
        with self.assertRaises(SystemExit) as cm, contextlib.redirect_stdout(io.StringIO()):
            sweep.main(self.args())
        self.assertIn(f"another sweep is running on {self.exp}: pid {other.pid}", str(cm.exception))
        self.assertEqual(self.calls(), [])
        self.assertTrue((self.exp / "sweep.lock").is_file())  # not ours: not removed
        other.kill()
        other.wait()
        self.assertEqual(self.go()[0], 0)  # a dead pid = stale lock: the sweep starts and removes its own lock
        self.assertFalse((self.exp / "sweep.lock").exists())
        reused = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])  # live pid that is not a sweep (reused after a reboot)
        self.addCleanup(reused.kill)
        (self.exp / "sweep.lock").write_text(json.dumps({"pid": reused.pid, "host": socket.gethostname(), "started": "then"}))
        self.assertEqual(self.go()[0], 0)

    def test_preflight_dirs_are_per_sweep_pid(self):
        sw = sweep.Sweep([], mock.MagicMock(min_free_mib=1, min_free_auto=False, train_cmd=None, full_eval_cmd=None), [0], self.exp, self.logs, "x")
        self.assertEqual(sw.pf_dir, self.exp / "_preflight" / str(os.getpid()))
        (self.exp / "_preflight" / "99999999").mkdir(parents=True)  # the folder of another (dead) sweep is not touched by this one
        sw.clean_preflight()
        self.assertTrue((self.exp / "_preflight" / "99999999").is_dir())

    def test_no_weights_file_skips_the_run_loudly(self):
        self.scratch = False
        with mock.patch.object(sweep, "find_weights", lambda *a, **k: None):
            code, out = self.go()
        self.assertEqual(code, 0, out)
        self.assertEqual(self.calls(), [])
        self.assertTrue(all(r[2].startswith("skipped: no weights file") for r in self.status().values()))
        self.assertIn("MISSING PRETRAINED WEIGHT FILES: 4 runs (4 SKIPPED; start with --allow-scratch", out)
        self.assertIn("https://drive.google.com/uc?id=", out)
        self.assertIn("models/pretrained/osnet_x0_25.pth or models/osnet_x0_25_imagenet.pth", out)
        with mock.patch.object(sweep, "find_weights", lambda *a, **k: None):  # --allow-scratch: trained from random weights, labelled
            self.scratch = True
            self.assertEqual(self.go()[0], 0)
        self.assertEqual(len(self.calls()), 4)
        self.assertEqual(self.status()["a"][7], "scratch (no weights file)")
        # a run with `init: scratch` always runs, even without --allow-scratch
        self.scratch = False
        (self.ctl / "calls.jsonl").unlink()
        shutil.rmtree(self.exp)
        self.yaml.write_text("runs:\n  - {id: s, stage: A, base: osnet_x0_25_e128, init: scratch}\n")
        self.go()
        self.assertEqual([c["id"] for c in self.calls()], ["s"])

    def test_fail_fast_pauses_the_queue_on_the_same_error(self):
        self.yaml = self.write_yaml("abcd")
        for i in "abc":
            self.mode(i, "enospc")
        code, out = self.go("--pause-seconds", "0.8", "--pause-window", "60")
        self.assertEqual(code, 1, out)
        calls = self.calls()
        self.assertEqual([c["id"] for c in calls], list("aabbccd") + list("abc"))
        t_last_c, t_d = [c["t"] for c in calls if c["id"] == "c"][1], [c["t"] for c in calls if c["id"] == "d"][0]
        self.assertGreater(t_d - t_last_c, 0.7)  # nothing started during the pause
        self.assertIn("PAUSED until", out)
        st = self.status()
        self.assertEqual([st[i][2] for i in "abcd"], ["failed", "failed", "failed", "done"])

    def test_different_errors_do_not_pause(self):
        self.mode("a", "enospc")
        self.mode("b", "fail")
        self.mode("c", "enospc")
        code, out = self.go("--pause-seconds", "30")
        self.assertEqual(code, 1)
        self.assertNotIn("PAUSED", out)
        self.assertEqual([c["id"] for c in self.calls()], list("aabbccd"))


class FailureTests(SchedulerCase):
    def test_retry_resume_continue_and_oom_requeue(self):
        self.mode("a", "fail_once")  # crashes after epoch 1, the retry resumes
        self.mode("b", "fail")  # fails twice -> failed, the sweep goes on
        self.mode("c", "oom_once")  # OOM -> requeued at the END, then fine
        code, out = self.go()
        self.assertEqual(code, 1, out)
        self.assertEqual([(c["id"], c["n"], c["resume"]) for c in self.calls()],
                         [("a", 0, False), ("a", 1, True), ("b", 0, False), ("b", 1, False), ("c", 0, False), ("d", 0, False), ("c", 1, False)])
        st = self.status()
        self.assertEqual([st[i][2] for i in "abcd"], ["done", "failed", "done", "done"])
        self.assertIn("boom", st["b"][-1])
        self.assertEqual(len((self.exp / "a" / "log.jsonl").read_text().splitlines()), 4)  # epochs 1, then 2-4 after the resume
        self.assertFalse(list(self.exp.glob("*/.running")))

    def test_second_oom_is_final(self):
        self.yaml = self.write_yaml("ab")
        self.mode("a", "fail")
        (self.ctl / "a.mode").write_text("fail")
        with mock.patch.object(sweep, "OOM", __import__("re").compile("boom")):  # the fake "fail" prints boom: treat it as an OOM
            self.go()
        self.assertEqual([c["id"] for c in self.calls()], ["a", "b", "a"])
        self.assertEqual(self.status()["a"][2], "failed: oom")

    def test_max_hours_stops_launching(self):
        (self.ctl / "delay").write_text("0.5")
        self.yaml = self.write_yaml("abcd")
        code, _ = self.go("--max-hours", "0.0004", "--epochs", "2")  # 1.44 s: two runs of ~1 s fit, the third cannot start
        st = self.status()
        self.assertEqual(code, 0)
        self.assertEqual(st["a"][2], "done")
        self.assertEqual(st["d"][2], "not started (max-hours)")
        self.assertLess(len(self.calls()), 4)


class TopTests(SchedulerCase):
    def test_top_n_full_eval(self):
        for i, m in zip("abcd", (0.9, 0.7, 0.8, 0.6)):
            (self.ctl / f"{i}.map").write_text(str(m))
        (self.ctl / "full_eval_a.mode").write_text("fail")
        self.smi.write_text("99999\n" * 5)
        cfg, work = Path(self.td.name) / "fe.yaml", Path(self.td.name) / "work"
        cfg.write_text("x: 1")
        code, out = self.go("--gpus", "3", "4", "--top", "2", "--full-eval-config", str(cfg), "--work", str(work))
        evals = self.calls("full_eval")
        self.assertEqual([c["id"] for c in evals], ["a", "c"])  # best first; a failing one does not stop the next
        self.assertTrue(all(c["gpu"] == "3" for c in evals))  # the first GPU, sequentially
        a = evals[0]
        self.assertEqual(a["weights"], str(self.exp / "a" / "best.pth"))
        self.assertEqual(a["device"], "cuda")
        self.assertIn(str(ROOT), a["pythonpath"])
        self.assertEqual(a["argv"][a["argv"].index("--encoder") + 1], "encoders.student:encode")
        for flag in ("--temporal-problems-only", "--recovery-direction", "both", "--batch", "64", "--device", "cuda"):
            self.assertIn(flag, a["argv"])
        st = self.status()
        self.assertEqual((st["full_eval_a"][1], st["full_eval_a"][2], st["full_eval_c"][2]), ("E", "failed", "done"))
        self.assertTrue((work / "c.done").is_file() and not (work / "a.done").exists())
        self.assertTrue((self.logs / "full_eval_a.log").is_file())
        self.assertEqual(code, 1)

    def test_full_eval_picks_the_free_gpu_and_waits(self):
        (self.ctl / "a.map").write_text("0.9")
        cfg, work = Path(self.td.name) / "fe.yaml", Path(self.td.name) / "work"
        cfg.write_text("x: 1")
        self.yaml = self.write_yaml("a")
        self.smi.write_text("99999\n" * 3 + "100\n99999\n")  # GPU 3 busy, GPU 4 free
        self.go("--gpus", "3", "4", "--top", "1", "--full-eval-config", str(cfg), "--work", str(work), "--min-free-mib", "12000")
        self.assertEqual([c["gpu"] for c in self.calls("full_eval")], ["4"])
        # every GPU busy for a while: it waits, and runs when one gets free
        shutil.rmtree(self.exp)
        (self.ctl / "calls.jsonl").unlink()
        (self.ctl / "a.count").unlink()
        self.smi.write_text("99999\n" * 5)
        (self.ctl / "delay").write_text("0.1")  # the train run takes 0.4 s
        busy_at = []

        def block_then_free():
            while not (self.ctl / "calls.jsonl").is_file() or not any(c["kind"] == "train" for c in self.all_calls()):
                time.sleep(0.02)
            self.smi.write_text("99999\n" * 3 + "100\n100\n")  # the run has its GPU; both are busy when the full evaluation asks
            busy_at.append(time.time())
            time.sleep(1.0)
            self.smi.write_text("99999\n" * 5)

        th = __import__("threading").Thread(target=block_then_free)
        th.start()
        self.go("--gpus", "3", "4", "--top", "1", "--full-eval-config", str(cfg), "--work", str(work), "--min-free-mib", "12000")
        th.join()
        ev = self.calls("full_eval")
        self.assertEqual(len(ev), 1)
        self.assertGreaterEqual(ev[0]["t"], busy_at[0] + 0.9, "the full evaluation started while every GPU was busy")

    def test_top_needs_config_and_work(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            sweep.main(self.args("--top", "2"))


class PreflightTests(SchedulerCase):
    preflight = True

    def test_pass_runs_first_and_cleans_up(self):
        code, out = self.go()
        self.assertEqual(code, 0, out)
        calls = self.all_calls()
        self.assertEqual([c["id"] for c in calls][:4], [f"_preflight__{i}" for i in "abcd"])  # all preflights before the first real run
        self.assertEqual([c["id"] for c in calls][4:], list("abcd"))
        a = self.pcalls()[0]["argv"]
        for needle in ("train.epochs=1", "train.warmup_epochs=0", "train.batches_per_epoch=4", "eval.every=1", "eval.max_query=100", "eval.max_gallery=800",
                       "output.log_md=null", "id=_preflight__a", "output.overwrite=true"):
            self.assertIn(needle, a)
        self.assertEqual(a[a.index(f"output.dir={self.exp / '_preflight' / str(os.getpid())}") - 1], "--set")
        self.assertEqual(a[a.index("--config") + 1], str(ROOT / "configs" / "distill" / "osnet_x0_25_e128.yaml"))
        self.assertIn("student.pretrained=false", a)  # the same overrides as the real run
        self.assertEqual(a[-2:], ["--device", "cuda"])
        self.assertFalse((self.exp / "_preflight").exists())
        self.assertTrue((self.logs / "preflight_a.log").is_file())
        md = (self.exp / "preflight.md").read_text()
        self.assertEqual(md.count("| ok |"), 4)
        self.assertIn("Estimated sweep: 4 runs to do", md)
        status = (self.exp / "sweep_status.md").read_text()
        self.assertIn("## Preflight", status)
        self.assertLess(status.index("## Preflight"), status.index("## Runs"))
        self.assertIn("Estimated sweep", status)
        self.assertEqual(self.status()["a"][2], "done")
        self.assertEqual(len(self.calls()), 4)

    def test_failure_skips_only_that_run(self):
        (self.ctl / "_preflight__b.mode").write_text("fail")
        code, out = self.go()
        self.assertEqual(code, 1)
        self.assertEqual([r[2] for r in self.status().values()][0], "done")
        st = self.status()
        self.assertTrue(st["b"][2].startswith("preflight failed:") and "boom" in st["b"][2], st["b"])
        self.assertEqual([c["id"] for c in self.calls()], ["a", "c", "d"])  # b is never trained
        md = (self.exp / "preflight.md").read_text()
        self.assertIn("FAILED: RuntimeError: boom", md)
        self.assertIn("1 PREFLIGHT FAILURES", md)
        self.assertIn("PREFLIGHT: 1 of 4 runs FAILED", out)
        self.assertFalse((self.exp / "_preflight").exists())

    def test_oom_in_the_preflight_is_a_failure_with_its_reason(self):
        (self.ctl / "_preflight__a.mode").write_text("oom_once")
        self.go()
        self.assertTrue(self.status()["a"][2].startswith("preflight failed: oom: "), self.status()["a"][2])
        self.assertEqual(len([c for c in self.pcalls() if c["id"] == "_preflight__a"]), 1)  # no retry of a preflight

    def test_strict_aborts_before_training(self):
        (self.ctl / "_preflight__c.mode").write_text("fail")
        code, out = self.go("--preflight-strict")
        self.assertEqual(code, 2)
        self.assertEqual(self.calls(), [])
        self.assertEqual(len(self.pcalls()), 4)
        self.assertIn("--preflight-strict", out)

    def test_all_failed_exits_with_a_clear_message(self):
        for i in "abcd":
            (self.ctl / f"_preflight__{i}.mode").write_text("fail")
        code, out = self.go()
        self.assertEqual(code, 2)
        self.assertEqual(self.calls(), [])
        self.assertIn("PREFLIGHT FAILED for every run", out)

    def test_preflight_only(self):
        code, _ = self.go("--preflight-only")
        self.assertEqual((code, self.calls()), (0, []))
        self.assertTrue((self.exp / "preflight.md").is_file())
        self.assertFalse((self.exp / "compare.md").exists())
        (self.ctl / "_preflight__d.mode").write_text("fail")
        self.assertEqual(self.go("--preflight-only")[0], 1)

    def test_finished_and_foreign_runs_are_not_preflighted(self):
        (self.exp / "a").mkdir(parents=True)
        (self.exp / "a" / "metrics.json").write_text("{}")
        (self.exp / "b").mkdir()
        alive = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)  # distill.train"])
        self.addCleanup(alive.kill)
        (self.exp / "b" / ".running").write_text(json.dumps({"pid": alive.pid, "host": socket.gethostname()}))
        self.ps = [f"python -m distill.train --config x/c.yaml --set id=c --set output.dir={self.exp}"]
        self.go()
        self.assertEqual([c["id"] for c in self.pcalls()], ["_preflight__d"])
        md = (self.exp / "preflight.md").read_text()
        self.assertIn("| finished |", md)
        self.assertEqual(md.count("| running elsewhere |"), 2)

    def test_busy_gpu_means_not_checked_not_failed(self):
        self.smi.write_text("100\n")
        code, _ = self.go("--min-free-mib", "12000", "--preflight-wait-seconds", "0.1", "--gpu-wait-hours", "0.00005")
        self.assertEqual((code, self.pcalls(), self.calls()), (3, [], []))
        self.assertIn("not checked: gpu 0 busy", (self.exp / "preflight.md").read_text())
        self.assertEqual({r[2] for r in self.status().values()}, {"not started (all GPUs busy too long)"})

    def test_peak_memory_warning_and_max_hours(self):
        (self.ctl / "a.peak").write_text("30000")
        (self.ctl / "a.spb").write_text("400")  # 4 epochs x 10 batches x 400 s = 4.4 h per run
        (self.ctl / "b.spb").write_text("400")
        self.smi.write_text("20000\n")
        self.go("--preflight-only", "--min-free-mib", "10000", "--max-hours", "1")
        md = (self.exp / "preflight.md").read_text()
        self.assertIn("a: peak 30000 MiB is above the 20000 MiB currently free", md)
        rows = {ln.split("|")[2].strip(): ln for ln in md.splitlines() if ln.startswith("| ") and ln.split("|")[1].strip().isdigit()}
        self.assertTrue(rows["a"].rstrip().endswith("| yes |"))  # starts at 0 h
        self.assertTrue(rows["b"].rstrip().endswith("NO (not started) |"))  # the only GPU is busy for 4.4 h
        self.assertIn("would not be started", md)

    def test_status_shows_estimates_and_peak(self):
        (self.ctl / "a.peak").write_text("1234")
        self.go()
        row = self.status()["a"]
        self.assertEqual(row[-2], "1234")  # peak MiB


class PreflightMathTests(unittest.TestCase):
    PF = {"ok": True, "sec_per_batch": 0.5, "train_images": 640, "eval_seconds_per_image": 0.001}

    def test_n_evals(self):
        self.assertEqual(preflight.n_evals(0, 60, 5), 12)
        self.assertEqual(preflight.n_evals(0, 12, 5), 3)  # epochs 5, 10 and the last one (12)
        self.assertEqual(preflight.n_evals(30, 60, 5), 6)
        self.assertEqual(preflight.n_evals(0, 60, 0), 0)

    def test_estimate(self):
        e = preflight.estimate(60, 0, 16, 4, None, 5, self.PF)  # 640 // 64 = 10 batches per epoch
        self.assertEqual(e["bpe"], 10)
        self.assertAlmostEqual(e["train_s"], 60 * 10 * 0.5)
        self.assertAlmostEqual(e["eval_s"], 12 * 13257 * 0.001)
        self.assertAlmostEqual(e["total_s"], 300 + 159.084)
        r = preflight.estimate(60, 30, 16, 4, 7, 5, self.PF)  # resumed after 30 epochs, batches_per_epoch fixed in the config
        self.assertAlmostEqual(r["train_s"], 30 * 7 * 0.5)
        self.assertAlmostEqual(r["eval_s"], 6 * 13257 * 0.001)
        self.assertEqual(preflight.estimate(60, 60, 16, 4, None, 5, self.PF)["total_s"], 0)
        self.assertEqual(preflight.estimate(10, 0, 32, 4, None, 5, {**self.PF, "train_images": 10})["bpe"], 1)  # never 0 batches

    def test_schedule(self):
        self.assertEqual(preflight.schedule([100, 100, 100], 2), [(0, 100), (0, 100), (100, 200)])
        self.assertEqual(preflight.schedule([100, 50, 10, 10], 2, 120), [(0, 100), (0, 50), (50, 60), (60, 70)])
        self.assertEqual(preflight.schedule([100, 100, 100], 1, 150), [(0, 100), (100, 200), None])  # starts before the limit, ends after it: still started
        self.assertEqual(preflight.schedule([], 3), [])

    def test_error_tail(self):
        self.assertEqual(preflight.error_tail("a\nRuntimeError: bad\nwarning: x\n"), "RuntimeError: bad")
        self.assertEqual(preflight.error_tail("config error: nope\n"), "config error: nope")
        self.assertEqual(preflight.error_tail("just text\nmore\n"), "more")
        self.assertEqual(preflight.error_tail(""), "no output")

    def test_build_stage_table_and_failures(self):
        jobs = [sweep.Job(f"r{i}", st, epochs=60, p=16, k=4, eval_every=5, pf=dict(self.PF)) for i, st in enumerate(["O1", "O1", "O2", "A"])]
        jobs[2].pf = {"ok": False, "why": "boom"}
        jobs[3].pf = {"ok": None, "why": "finished"}
        text = preflight.build(jobs, 2, max_hours=None, free_mib=None)
        total = 300 + 159.084
        self.assertIn(f"2 runs to do, {preflight._h(total * 2)} GPU-hours in total = {preflight._h(total)} h on 2 GPU(s)", text)
        self.assertIn("**1 PREFLIGHT FAILURES (skipped): r2: boom**", text)
        stage_rows = [ln for ln in text.splitlines() if ln.startswith(("| O1 ", "| O2 ", "| A "))]
        self.assertEqual([ln.split("|")[2].strip() for ln in stage_rows], ["2 of 2", "0 of 1", "0 of 1"])
        self.assertIsNone(jobs[2].est)
        self.assertEqual(jobs[0].sched, (0.0, total))


class CompareRankTests(unittest.TestCase):
    def test_rank_top_ids(self):
        with tempfile.TemporaryDirectory() as td:
            for i, m in (("a", 0.5), ("b", 0.7), ("c", 0.6), ("none", None)):
                (Path(td) / i).mkdir()
                (Path(td) / i / "metrics.json").write_text(json.dumps({"id": i, "student": {"backbone": "bb"}, "input_size": [1, 1], "epochs_done": 1, "epochs": 1,
                                                                       "finished": True, "best": None if m is None else {"mAP": m}}))
            self.assertEqual(compare.rank(td), [("b", 0.7), ("c", 0.6), ("a", 0.5)])  # a run without an evaluation is not ranked
            self.assertEqual(compare.rank(td, top=2), [("b", 0.7), ("c", 0.6)])
            self.assertEqual(compare.rank(td, ids={"a", "c"}), [("c", 0.6), ("a", 0.5)])
            self.assertEqual(compare.rank(td, ids={"a", "c", "b"}, top=1), [("b", 0.7)])
            self.assertEqual(len(compare.table(td, top=2).splitlines()), 2 + 2)
            self.assertEqual(len(compare.table(td, ids=["a"]).splitlines()), 2 + 1)
            self.assertEqual(len(compare.table(td).splitlines()), 2 + 4)


class SignalTests(SchedulerCase):
    def test_sigterm_stops_cleanly(self):
        self.mode("a", "sleep")
        proc = subprocess.Popen([sys.executable, "-m", "distill.sweep", *self.args()], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                env={**os.environ, "PYTHONPATH": str(ROOT)})
        try:
            deadline = time.time() + 30
            while time.time() < deadline and not (self.exp / "a" / "last.pth").is_file():
                time.sleep(0.1)
            self.assertTrue((self.exp / "a" / "last.pth").is_file(), "the fake run never started")
            self.assertTrue((self.exp / "a" / ".running").is_file())
            child = self.calls()[0]["pid"]
            proc.send_signal(signal.SIGTERM)
            code = proc.wait(timeout=30)
        finally:
            if proc.poll() is None:
                proc.kill()
        out = proc.stdout.read()
        proc.stdout.close()
        self.assertEqual(code, 130, out)
        time.sleep(0.2)
        with self.assertRaises(ProcessLookupError):
            os.kill(child, 0)  # the child was terminated
        self.assertFalse(list(self.exp.glob("*/.running")))  # lock removed
        self.assertTrue((self.exp / "a" / "last.pth").is_file())  # resumable
        st = self.status()
        self.assertEqual([st[i][2] for i in "abcd"], ["interrupted"] + ["not started (interrupted)"] * 3)
        self.assertFalse((self.exp / "compare.md").exists())


class EndToEnd(unittest.TestCase):
    """Two real distill.train runs (stub teacher, fake VeRi tree, CPU, 2 epochs x 2 batches) driven by the sweep, then a rerun that resumes."""

    def test_two_runs_then_resume(self):
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            root = make_fake_veri(t / "veri")
            lm = t / "lm.json"
            lm.write_text(json.dumps({"pid_to_row": {str(p): r for p, r in LABELS.items()}, "excluded_pids": [], "n_rows": len(LABELS)}))
            (t / "s.yaml").write_text(
                "runs:\n  - {id: hard, stage: A, base: osnet_x0_25_e128, set: {loss.weights.embed: 0, loss.weights.relation: 0, loss.weights.logit: 0}}\n"
                "  - {id: distill, stage: A, base: osnet_x0_25_e128, set: {loss.weights.id: 0, loss.weights.triplet: 0}}\n")
            argv = ["--sweep", str(t / "s.yaml"), "--experiments", str(t / "exp"), "--logs", str(t / "logs"), "--label-map", str(lm), "--epochs", "2", "--gpus", "0", "--allow-scratch", "--shared-dir", str(t / "shared"),
                    "--device", "cpu", "--train-cmd", f"{sys.executable} -m distill.tests.stub_train", "--poll-seconds", "0.05",
                    *[a for kv in ("data.root=" + str(root), "data.num_workers=0", "student.student_input=[64,32]", "train.p=3", "train.k=2",
                                   "train.batches_per_epoch=2", "eval.batch=8", "eval.workers=0", "output.log_md=null", "teacher.weights=x", "teacher.repo=y")
                      for a in ("--set", kv)]]
            env = {"PYTHONPATH": str(ROOT)}
            with mock.patch.dict(os.environ, env), mock.patch.object(sweep, "ps_lines", lambda: []), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(sweep.main(argv), 0, (t / "logs" / "hard.log").read_text()[-2000:])
                for id_ in ("hard", "distill"):
                    m = json.loads((t / "exp" / id_ / "metrics.json").read_text())
                    self.assertEqual((m["epochs_done"], m["finished"]), (2, True))
                    self.assertTrue((t / "exp" / id_ / "best.pth").is_file() and (t / "exp" / id_ / "last.pth").is_file())
                self.assertEqual(len((t / "exp" / "compare.md").read_text().splitlines()), 4)
                pf = (t / "exp" / "preflight.md").read_text()  # the preflight ran first, through the real distill.train
                self.assertEqual(pf.count("| ok |"), 2, pf)
                self.assertFalse((t / "exp" / "_preflight").exists())
                self.assertTrue((t / "logs" / "preflight_hard.log").is_file())
                self.assertIn("sweep_meta", " ".join(p.name for p in (t / "exp" / "hard").iterdir()))
                self.assertTrue((t / "exp" / "osnet_report.md").is_file())  # written at the end of the sweep (no baseline run here)
                self.assertIn("NOT FINISHED, no deltas", (t / "exp" / "osnet_report.md").read_text())
                (t / "exp" / "distill" / "metrics.json").unlink()  # as if it had been interrupted after its last epoch
                self.assertEqual(sweep.main(argv), 0, (t / "logs" / "distill.log").read_text()[-2000:])
            log = (t / "logs" / "distill.log").read_text()
            self.assertIn("[resume]", log)
            self.assertTrue((t / "exp" / "distill" / "metrics.json").is_file())
            self.assertIn("done", (t / "exp" / "sweep_status.md").read_text())


if __name__ == "__main__":
    unittest.main()
