"""Markdown comparison table of the distilled students (embedding-size study): one row per experiments/<id>/metrics.json.

    python -m distill.compare [--experiments experiments] [--md out.md] [--teacher experiments/teacher_reference.json]

Columns: id, student (backbone), embed_dim, input size, params total / deploy (millions; deploy = what encode() runs), mAP and
rank-1/5/10 of the best epoch (percent, VeRi query vs test), epochs done / planned. When the teacher file exists (written by
`python -m distill.eval_veri --model teacher --data-root <VeRi> --out experiments/teacher_reference.json`) a reference row with the
teacher's 2048-d result is added first (its parameter counts are not measured: "-"). Runs without an evaluation show "-".
Sorted by backbone, then embed_dim. When a run was trained with internal data, three columns of the internal validation videos are added
(TAR at FAR 1 %, the same against look-alikes, top-1 against the vehicles of the same video); --teacher-internal adds the teacher's values,
the json printed by `python -m distill.internal --root <set> --teacher`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HEADER = ["id", "student", "embed_dim", "input", "params total (M)", "params deploy (M)", "mAP", "rank-1", "rank-5", "rank-10", "epochs"]
INTERNAL = {"int_tar1": "internal TAR@FAR1%", "int_tar1_hard": "look-alike TAR@FAR1%", "int_top1": "internal top-1"}


def _pct(v) -> str:
    return "-" if v is None else f"{v * 100:.2f}"


def _m(v) -> str:
    return "-" if v is None else f"{v / 1e6:.2f}"


def student_row(m: dict) -> list[str]:
    best = m.get("best") or {}
    h, w = m["input_size"]
    p = m.get("params") or {}
    return [m["id"], m["student"]["backbone"], str(m.get("embed_dim", m.get("feat_dim"))), f"{h}x{w}", _m(p.get("total")), _m(p.get("deploy")),
            _pct(best.get("mAP")), _pct(best.get("rank1")), _pct(best.get("rank5")), _pct(best.get("rank10")),
            f"{m['epochs_done']}/{m['epochs']}" + ("" if m.get("finished") else " (unfinished)")]


def teacher_row(t: dict) -> list[str]:
    cmc = {int(k): v for k, v in t["CMC"].items()}
    return ["teacher", "FastReID SBS R50-ibn", "2048", "256x256", "-", "-", _pct(t["mAP"]), _pct(cmc.get(1)), _pct(cmc.get(5)), _pct(cmc.get(10)), "-"]


def table(experiments, teacher_file=None, teacher_internal=None) -> str:
    experiments = Path(experiments)
    rows = []
    for path in sorted(experiments.glob("*/metrics.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        rows.append((m["student"]["backbone"], m.get("embed_dim", m.get("feat_dim")) or 0, m["id"], student_row(m), m.get("best") or {}))
    rows.sort(key=lambda r: r[:3])
    ours = any(k in r[4] for r in rows for k in INTERNAL)
    header = HEADER + (list(INTERNAL.values()) if ours else [])
    body = [r[3] + ([_pct(r[4].get(k)) for k in INTERNAL] if ours else []) for r in rows]
    tf = Path(teacher_file) if teacher_file else experiments / "teacher_reference.json"
    if tf.is_file():
        t = json.loads(Path(teacher_internal).read_text(encoding="utf-8")) if teacher_internal else {}
        body.insert(0, teacher_row(json.loads(tf.read_text(encoding="utf-8"))) + ([_pct(t.get(k)) for k in INTERNAL] if ours else []))
    if not body:
        raise SystemExit(f"no {experiments}/*/metrics.json found: train a student first (scripts/train_distill.sh)")
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines) + "\n"


def main(argv=None) -> str:
    ap = argparse.ArgumentParser(prog="python -m distill.compare", description=__doc__.split("\n")[0])
    ap.add_argument("--experiments", default="experiments")
    ap.add_argument("--teacher", help="teacher metrics json (default <experiments>/teacher_reference.json)")
    ap.add_argument("--teacher-internal", help="json of `python -m distill.internal --teacher` (columns of the internal videos)")
    ap.add_argument("--md", help="also write the table to this file")
    args = ap.parse_args(argv)
    text = table(args.experiments, args.teacher, args.teacher_internal)
    print(text, end="")
    if args.md:
        Path(args.md).write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    main()
