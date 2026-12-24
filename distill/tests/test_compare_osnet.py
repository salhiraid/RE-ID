"""distill.compare_osnet on fake metrics.json / sweep_meta.json files: ranking, deltas, per-axis best, noise threshold, Pareto, missing runs, plots."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from distill import compare_osnet as co

B = "osnet_x0_5_e128"


def add(exp: Path, id_, mAP, r1=None, *, epochs=60, init="imagenet (models/osnet_x0_5_imagenet.pth)", axis="loss", value=None, deploy=0.53, embed=128, backbone="osnet_x0_5", baseline=False, config_id=None, seed=0, finished=True,
        input_size=(256, 128), stage="O2", meta=True, best=True):
    d = exp / id_
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({
        "id": id_, "student": {"backbone": backbone}, "input_size": list(input_size), "embed_dim": embed, "params": {"total": (deploy + 0.3) * 1e6, "deploy": deploy * 1e6},
        "epochs_done": epochs if finished else 20, "epochs": epochs, "finished": finished, "seconds": 3600,
        "best": {"mAP": mAP, "rank1": r1 or mAP + 0.1, "rank5": mAP + 0.2, "rank10": mAP + 0.25, "epoch": 55} if best else None}))
    if meta:
        (d / "sweep_meta.json").write_text(json.dumps({"id": id_, "stage": stage, "axis": axis, "value": value or id_, "baseline": baseline, "config_id": config_id or id_,
                                                       "seed": seed, "init": init}))


def make_exp(td, seeds=True) -> Path:
    exp = Path(td)
    add(exp, B, 0.70, 0.80, axis="width_embed", value="x0.5 e128", baseline=True, stage="O1")
    if seeds:
        add(exp, B + "__s1", 0.71, axis="seed", value="seed 1", config_id=B, seed=1, stage="O5")
        add(exp, B + "__s2", 0.69, axis="seed", value="seed 2", config_id=B, seed=2, stage="O5")
    add(exp, "osnet_x0_5_e256", 0.74, axis="width_embed", value="x0.5 e256", deploy=0.50, embed=256, stage="O1")
    add(exp, "osnet_x0_25_e128", 0.60, axis="width_embed", value="x0.25 e128", deploy=0.135, backbone="osnet_x0_25", stage="O1")
    add(exp, B + "__hard_only", 0.66, axis="loss", value="hard_only")
    add(exp, B + "__no_logit", 0.705, axis="loss", value="no_logit")
    add(exp, B + "__in64x32", 0.50, axis="input", value="64x32", input_size=(64, 32), stage="O3")
    add(exp, "resnet18_e128", 0.90, backbone="resnet18", axis="family", value="resnet18 e128", deploy=11.2, stage="A")
    add(exp, B + "__lr0.1", 0.1, axis="optim", value="lr0.1", finished=False, stage="O4")
    add(exp, "osnet_manual", 0.65, meta=False)  # a run without sweep_meta: axis "other", value = id
    (exp / "teacher_reference.json").write_text(json.dumps({"mAP": 0.80, "CMC": {"1": 0.95, "5": 0.98, "10": 0.99}}))
    status = ["| id | stage | status | gpu | epoch | best mAP | best R1 | init | started | seconds | est h | peak MiB | note |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
              "| osnet_x0_5_e64 | O1 | failed | 0 | 3/60 | - | - | x | - | 0 | - | - | exit 1: RuntimeError: boom |",
              f"| {B} | O1 | done | 0 | 60/60 | 70.0 | 80.0 | x | - | 0 | - | - |  |",
              "| osnet_x0_5_e128__no_id | O2 | preflight failed: oom | - | 0/60 | - | - | x | - | 0 | - | - |  |",
              "| resnet18_e256 | A | queued | - | 0/60 | - | - | x | - | 0 | - | - |  |"]
    (exp / "sweep_status.md").write_text("# status\n\n## Runs\n\n" + "\n".join(status) + "\n")
    return exp


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.exp = make_exp(self.td.name)
        self.addCleanup(self.td.cleanup)

    def section(self, text, n):
        return text.split(f"## {n}. ")[1].split("\n## ")[0]

    def test_ranking_deltas_and_noise(self):
        text = co.report(self.exp)
        s1 = self.section(text, 1)
        rows = [ln.split(" | ") for ln in s1.splitlines() if ln.startswith("| ") and ln[2].isdigit()]
        self.assertEqual([r[1] for r in rows][:3], ["osnet_x0_5_e256", B + "__s1", B + "__no_logit"])  # mAP .74, .71, .705
        self.assertEqual(len(rows), 9)  # 3 baseline seeds, e256, x0_25, hard_only, no_logit, in64x32, manual; not the unfinished lr0.1 nor resnet18
        e256 = rows[0]
        self.assertIn("+4.00", " ".join(e256))  # baseline = mean of 3 seeds = 0.70
        self.assertNotIn("resnet18", text)  # only OSNet
        self.assertNotIn("lr0.1 |", s1)
        self.assertIn("imagenet (models/osnet_x0_5_imagenet.pth)", s1)
        self.assertIn("Noise threshold 2.00 mAP points: 2 x the std of the baseline over 3 seeds (1.00)", text)

    def test_axis_tables_and_what_matters(self):
        text = co.report(self.exp)
        s2 = self.section(text, 2)
        self.assertIn("### width x embedding size", s2)
        self.assertIn("x0.5 e128 (baseline)", s2)
        self.assertIn("**best** x0.5 e256", s2)
        loss = s2.split("### losses")[1].split("###")[0]
        self.assertIn("**best** no_logit | osnet_x0_5_e128__no_logit | 70.50 | 80.50 | +0.50 | +0.50 | no |", loss)  # within the 2.00 noise
        self.assertIn("| hard_only | osnet_x0_5_e128__hard_only | 66.00 | 76.00 | -4.00 | -4.00 | yes |", loss)
        self.assertIn("**best** no_logit", loss)
        self.assertIn("### other runs", s2)
        s3 = self.section(text, 3)
        wide = [ln for ln in s3.splitlines() if ln.startswith("| width_embed")][0]
        self.assertIn("x0.5 e256 (+4.00)", wide)
        self.assertIn("x0.25 e128 (-10.00)", wide)
        self.assertIn("MEANINGFUL", wide)
        self.assertIn("| 14.00 |", wide)  # spread .74 - .60
        self.assertIn("Seed repeats: `osnet_x0_5_e128` n=3 mAP 70.00 std 1.00", s3)
        axes = [ln.split("|")[1].strip() for ln in s3.splitlines() if ln.startswith("| ") and ("MEANINGFUL" in ln or "within noise" in ln)]
        self.assertEqual(axes, ["input", "width_embed", "other", "loss"])  # by spread: 20, 14, 5, 4.5 points

    def test_noise_override_and_no_baseline(self):
        text = co.report(self.exp, noise=0.1)
        self.assertIn("given by --noise", text)
        self.assertIn("**best** no_logit | osnet_x0_5_e128__no_logit | 70.50 | 80.50 | +0.50 | +0.50 | yes |", text)
        with tempfile.TemporaryDirectory() as td:
            exp = make_exp(td, seeds=False)
            self.assertIn("the default 0.5 (the baseline has ONE seed", co.report(exp))
            self.assertIn("NOT FINISHED, no deltas", co.report(exp, baseline="nope"))

    def test_teacher_gap_pareto_and_missing(self):
        text = co.report(self.exp)
        s4 = self.section(text, 4)
        self.assertIn("teacher (2048-d) | 80.00 | 95.00", s4)
        self.assertIn("best OSNet `osnet_x0_5_e256` | 74.00", s4)
        self.assertIn("| gap (points) | -6.00 | -11.00 | -4.00 | +0.00 |", s4)
        runs, _ = co.load_runs(self.exp)
        self.assertEqual([r["id"] for r in co.pareto(runs, "deploy")], ["osnet_x0_25_e128", "osnet_x0_5_e256"])  # e256 dominates every 0.53 M run
        self.assertEqual([r["id"] for r in co.pareto(runs, "embed")], [B + "__s1", "osnet_x0_5_e256"])
        s6 = self.section(text, 6)
        self.assertIn("| osnet_x0_5_e64 | O1 | failed | exit 1: RuntimeError: boom |", s6)
        self.assertIn("preflight failed: oom", s6)
        self.assertIn(B + "__lr0.1", s6)  # metrics.json but unfinished
        self.assertNotIn("resnet18_e256", s6)  # not an OSNet run
        self.assertNotIn(f"| {B} | O1 | done", s6)

    def test_main_writes_report_and_plots(self):
        out = Path(self.td.name) / "rep" / "osnet_report.md"
        with contextlib.redirect_stdout(io.StringIO()):
            co.main(["--experiments", str(self.exp), "--out", str(out), "--plots"])
        self.assertTrue(out.is_file())
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib not installed: no plots")
        pngs = sorted(p.name for p in out.parent.glob("*.png"))
        self.assertEqual(pngs, ["osnet_report_delta.png", "osnet_report_embed.png", "osnet_report_params.png"])
        self.assertTrue(all((out.parent / p).stat().st_size > 1000 for p in pngs))
        self.assertIn("![osnet_report_delta](osnet_report_delta.png)", out.read_text())

    def test_other_epochs_or_init_are_not_compared(self):
        with tempfile.TemporaryDirectory() as td:
            exp = make_exp(td)
            add(exp, B + "__epochs30", 0.40, axis="optim", value="epochs30", epochs=30, stage="O4")
            add(exp, B + "__epochs120", 0.80, axis="optim", value="epochs120", epochs=120, stage="O4")
            add(exp, B + "__scratch", 0.30, axis="data_init", value="scratch", init="scratch", stage="O5")
            add(exp, B + "__s3", 0.99, axis="seed", value="seed 3", config_id=B, seed=3, epochs=30, stage="O1")  # a seed repeat of another length is no repeat
            text = co.report(exp)
            s1, s2 = self.section(text, 1), self.section(text, 2)
            self.assertIn("comparable with the baseline (60 epochs, imagenet init)", s1)
            main, apart = s1.split("### Not comparable")
            for i in ("epochs30", "epochs120", "scratch", "__s3"):
                self.assertNotIn(i, main)  # not ranked with a delta, not in the axis tables
                self.assertIn(i, apart)
                self.assertNotIn(i, s2)
            self.assertIn("| epochs |", apart)
            self.assertIn("n/a", apart)
            self.assertIn("2 x the std of the baseline over 3 seeds (1.00)", text)  # the 30-epoch seed is not in the baseline mean / noise
            self.assertIn("Seed repeats: `osnet_x0_5_e128` n=3 mAP 70.00", text)
            runs = co.load_runs(exp)[0]
            comp = co.comparable(runs, next(r for r in runs if r["id"] == B))
            self.assertNotIn(B + "__epochs120", [r["id"] for r in co.pareto(comp, "deploy")])
            self.assertIn("best OSNet `osnet_x0_5_e256` | 74.00", self.section(text, 4))  # the 120-epoch .80 run is not "the best OSNet"
            row = [ln for ln in s1.splitlines() if "| osnet_x0_5_e256 |" in ln][0]
            self.assertIn("| 60 |", row)  # the epochs column

    def test_nothing_to_report(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(SystemExit):
                co.report(Path(td))


if __name__ == "__main__":
    unittest.main()
