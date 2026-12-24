"""distill.sweep: plan, dry run, skip / lock / resume decisions, status file, GPU gate, retry / OOM requeue, max-hours, signals, top-N full evaluation, and a
real tiny end-to-end (2 runs through distill.train with the stub teacher). The scheduler tests use distill/tests/fake_cmd.py as the train command."""
from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from distill import compare, sweep, train
from distill.tests.helpers import LABELS, make_fake_veri

ROOT = Path(__file__).resolve().parents[2]
FAKE = f"{sys.executable} {Path(__file__).with_name('fake_cmd.py')}"
SWEEP_YAML = ROOT / "configs" / "distill" / "sweep.yaml"
EXPECTED = (["osnet_x0_5_e128", "osnet_x0_5_e256", "resnet18_e128", "resnet18_e256", "mobilenetv3_e128", "mobilenetv3_e256", "efficientnet_b0_e128",
             "efficientnet_b0_e256", "osnet_x0_25_e128"]
            + [f"osnet_x0_5_e128__{t}" for t in ("hard_only", "distill_only", "no_logit", "no_relation", "no_embed", "all_x2", "in256x256", "in128x64", "scratch")]
            + ["osnet_x0_5_e64"])


def sets(job) -> dict:
    return dict(job.sets)


class PlanTests(unittest.TestCase):
    def test_stages_ids_and_overrides(self):
        jobs = sweep.build_plan(SWEEP_YAML, ROOT, "/tmp/exp", 60, "/tmp/lm.json")
        self.assertEqual([j.id for j in jobs], EXPECTED)
        self.assertEqual("".join(j.stage for j in jobs), "A" * 9 + "B" * 6 + "C" * 2 + "D" * 2)
        by = {j.id: j for j in jobs}
        s = sets(by["osnet_x0_5_e128__hard_only"])
        self.assertEqual([s[f"loss.weights.{k}"] for k in ("embed", "relation", "logit", "id", "triplet")], [0, 0, 0, 1.0, 1.0])
        self.assertEqual(sets(by["osnet_x0_5_e128__distill_only"])["loss.weights.id"], 0)
        self.assertEqual(sets(by["osnet_x0_5_e128__all_x2"])["loss.weights.relation"], 2.0)
        self.assertEqual(sets(by["osnet_x0_5_e128__in128x64"])["student.student_input"], [128, 64])
        for j in jobs:  # every plan entry is a valid train config; the sweep keys are present
            cfg = train.load_config(j.base, dict(j.sets))
            self.assertEqual((cfg["id"], cfg["data"]["label_map"], cfg["output"]["dir"]), (j.id, "/tmp/lm.json", "/tmp/exp"))
            self.assertEqual((cfg["train"]["epochs"], cfg["train"]["warmup_epochs"]), (60, 5))
        e64 = train.load_config(by["osnet_x0_5_e64"].base, dict(by["osnet_x0_5_e64"].sets))
        self.assertEqual((e64["student"]["backbone"], e64["student"]["embed_dim"]), ("osnet_x0_5", 64))
        self.assertEqual(sets(by["osnet_x0_5_e128__hard_only"])["id"], "osnet_x0_5_e128__hard_only")

    def test_epochs_warmup_cli_sets_filters(self):
        for n, w in ((120, 5), (60, 5), (20, 2), (9, 0), (2, 0), (1, 0)):
            j = sweep.build_plan(SWEEP_YAML, ROOT, "/tmp/e", n, "/tmp/l", only=["resnet18_e128"])[0]
            self.assertEqual((sets(j)["train.epochs"], sets(j)["train.warmup_epochs"]), (n, w))
        jobs = sweep.build_plan(SWEEP_YAML, ROOT, "/tmp/e", 60, "/tmp/l", stages=["C", "D"], cli_sets=[("data.num_workers", 2)])
        self.assertEqual(len(jobs), 4)
        self.assertTrue(all(sets(j)["data.num_workers"] == 2 for j in jobs))
        self.assertEqual([j.id for j in sweep.build_plan(SWEEP_YAML, ROOT, "/tmp/e", 60, "/tmp/l", stages=["A"], only=["osnet_x0_5_e256", "resnet18_e128"])],
                         ["resnet18_e128", "osnet_x0_5_e256"][::-1])
        for bad in (dict(stages=["Z"]), dict(only=["nope"]), dict(stages=["C"], only=["resnet18_e128"])):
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
            by = {j.id: j for j in sweep.build_plan(SWEEP_YAML, root, root / "exp", 60, "lm.json")}
            self.assertEqual(sets(by["osnet_x0_5_e256"])["student.pretrained_path"], str((root / "models" / "osnet_x0_5_imagenet.pth").resolve()))
            self.assertNotIn("student.pretrained", sets(by["osnet_x0_5_e256"]))
            self.assertEqual(sets(by["osnet_x0_5_e256"])["data.label_map"], str(root / "lm.json"))
            self.assertIn("imagenet (models/osnet_x0_5_imagenet.pth)", by["osnet_x0_5_e256"].init)
            self.assertEqual(sets(by["resnet18_e128"])["student.pretrained_path"], str((root / "models" / "pretrained" / "resnet18.pth").resolve()))
            for missing in ("mobilenetv3_e128", "efficientnet_b0_e256", "osnet_x0_25_e128"):  # no file: random init, never a download
                self.assertEqual(sets(by[missing])["student.pretrained"], False)
                self.assertNotIn("student.pretrained_path", sets(by[missing]))
                self.assertEqual(by[missing].init, "scratch (no weights file)")
            scratch = by["osnet_x0_5_e128__scratch"]  # the file exists, but this run never uses it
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
        manual = "python -m distill.train --config configs/distill/osnet_x0_5_e128.yaml --set train.epochs=120 --device cuda"
        self.assertTrue(sweep.runs_id(manual, "osnet_x0_5_e128"))
        self.assertFalse(sweep.runs_id(manual, "osnet_x0_5_e128__hard_only"))
        self.assertFalse(sweep.runs_id(manual, "osnet_x0_5_e256"))
        self.assertTrue(sweep.runs_id("/v/bin/python -m distill.train --config /r/c/base.yaml --set id=foo --set a=1", "foo"))
        self.assertFalse(sweep.runs_id("python -m distill.train --config configs/distill/foo.yaml --set id=bar", "foo"))
        self.assertFalse(sweep.runs_id("python -m distill.eval_veri --config foo.yaml --set id=foo", "foo"))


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
        script.write_text('#!/bin/sh\ncase "$*" in *index*) n=$(wc -l < "$FAKE_SMI"); seq 0 $((n-1));; *) cat "$FAKE_SMI";; esac\n')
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

    def args(self, *extra) -> list[str]:
        return ["--sweep", str(self.yaml), "--experiments", str(self.exp), "--logs", str(self.logs), "--label-map", str(self.lm), "--train-cmd", FAKE,
                "--full-eval-cmd", FAKE, "--poll-seconds", "0.05", "--refresh-seconds", "0.2", "--epochs", "4", "--gpus", "0", *extra]

    def go(self, *extra) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = sweep.main(self.args(*extra))
        return code, buf.getvalue()

    def calls(self, kind="train") -> list[dict]:
        p = self.ctl / "calls.jsonl"
        return [c for c in map(json.loads, p.read_text().splitlines()) if c["kind"] == kind] if p.is_file() else []

    def status(self) -> dict[str, list[str]]:
        rows = (self.exp / "sweep_status.md").read_text().splitlines()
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
        self.assertIn("-m distill.sweep --sweep", text)  # the launch command at the top
        self.assertIn("--epochs 4", text.split("| id |")[0])
        self.assertFalse(list(self.exp.glob("*.tmp")))
        self.assertFalse(list(self.exp.glob("*/.running")))
        self.assertTrue((self.logs / "a.log").is_file())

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
        locks = {"a": {"pid": os.getpid(), "host": socket.gethostname()},  # live
                 "b": {"pid": dead.pid, "host": socket.gethostname()},  # stale: pid is gone
                 "c": {"pid": dead.pid, "host": "another-host"}}  # other machine: cannot be checked, trusted
        for id_, info in locks.items():
            (self.exp / id_).mkdir(parents=True)
            (self.exp / id_ / ".running").write_text(json.dumps(info))
        self.ps = ["python -m distill.train --config configs/distill/osnet_x0_25_e128.yaml --set id=d --device cuda"]
        self.assertEqual(self.go()[0], 0)
        st = self.status()
        self.assertEqual([st[i][2] for i in "abcd"], ["running elsewhere: skipped", "done", "running elsewhere: skipped", "running elsewhere: skipped"])
        self.assertEqual([c["id"] for c in self.calls()], ["b"])
        self.assertTrue((self.exp / "a" / ".running").is_file())  # somebody else's lock is not removed
        self.assertFalse((self.exp / "b" / ".running").exists())
        self.assertFalse((self.exp / "d").exists())  # no empty folder left behind

    def test_manual_run_found_by_ps(self):
        self.yaml = self.write_yaml(["osnet_x0_5_e128", "osnet_x0_5_e128__no_logit"])
        self.ps = ["/v/bin/python -m distill.train --config configs/distill/osnet_x0_5_e128.yaml --set train.epochs=120 --device cuda"]
        self.go()
        self.assertEqual(self.status()["osnet_x0_5_e128"][2], "running elsewhere: skipped")
        self.assertEqual([c["id"] for c in self.calls()], ["osnet_x0_5_e128__no_logit"])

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
        self.assertIn("4 runs x 4 epochs", out)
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

    def test_gives_up_on_a_busy_gpu(self):
        self.smi.write_text("100\n")
        code, _ = self.go("--min-free-mib", "12000", "--gpu-wait-seconds", "0.2")
        self.assertEqual(code, 0)
        self.assertEqual({r[2] for r in self.status().values()}, {"skipped: gpu busy"})
        self.assertEqual(self.calls(), [])
        self.assertFalse(list(self.exp.glob("*/.running")))

    def test_busy_gpu_is_bypassed_by_a_free_one(self):
        self.smi.write_text("100\n99999\n")
        self.go("--gpus", "0", "1", "--min-free-mib", "12000", "--gpu-wait-seconds", "0.3")
        self.assertTrue(self.calls())
        self.assertEqual({c["gpu"] for c in self.calls()}, {"1"})
        self.assertTrue(all(r[2] in ("done", "skipped: gpu busy") for r in self.status().values()))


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

    def test_top_needs_config_and_work(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            sweep.main(self.args("--top", "2"))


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
            argv = ["--sweep", str(t / "s.yaml"), "--experiments", str(t / "exp"), "--logs", str(t / "logs"), "--label-map", str(lm), "--epochs", "2", "--gpus", "0",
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
                (t / "exp" / "distill" / "metrics.json").unlink()  # as if it had been interrupted after its last epoch
                self.assertEqual(sweep.main(argv), 0, (t / "logs" / "distill.log").read_text()[-2000:])
            log = (t / "logs" / "distill.log").read_text()
            self.assertIn("[resume]", log)
            self.assertTrue((t / "exp" / "distill" / "metrics.json").is_file())
            self.assertIn("done", (t / "exp" / "sweep_status.md").read_text())


if __name__ == "__main__":
    unittest.main()
