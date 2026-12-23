"""Diagnostic: does our train label map line up with the teacher's classifier rows?

    .venv-models/bin/python -m distill.check_labels --data-root /data/VeRi [--n 2000] [--device cuda]   # REID_WEIGHTS / REID_REPO env

Runs the teacher on about n train images (evenly spread over the classes, eval transform). For each of our sorted-string
classes it takes the MODAL teacher argmax row and prints: number of classes (ours vs the teacher's), how many classes map to
themselves (row == label), the histogram of offsets (row - label), and the teacher ID top-1 accuracy. If the offsets are 0
up to some class and one constant non-zero shift after it, the teacher's training set lacked (or had an extra) identity
there: it prints the candidate pid(s) for VeRiDataset(..., exclude_pids=[...]); among the candidates the one the teacher is
least confident about (lowest mean top logit) is the missing id, because the teacher never saw it. Exit code 1 when the
accuracy is below 0.5, so a script can abort on it.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import numpy as np
import torch

from .data import TEACHER_SIZE, VeRiDataset, build_transform


def analyse(labels, preds, top_logits, pids_by_label) -> dict:
    """labels / preds / top_logits: per sampled image (our label, teacher argmax row, teacher max logit);
    pids_by_label: our class index -> raw pid. -> dict(offsets {label: modal row - label}, histogram, accuracy, shift)."""
    labels, preds, top = np.asarray(labels), np.asarray(preds), np.asarray(top_logits)
    modal = {l: Counter(preds[labels == l].tolist()).most_common(1)[0][0] for l in sorted(set(labels.tolist()))}
    offsets = {l: row - l for l, row in modal.items()}
    conf = {l: float(top[labels == l].mean()) for l in offsets}
    out = {"offsets": offsets, "histogram": dict(sorted(Counter(offsets.values()).items())),
           "identity": sum(o == 0 for o in offsets.values()), "classes": len(offsets),
           "accuracy": float((preds == labels).mean()), "shift": None}
    ls = sorted(offsets)
    # missing id at index i: offset 0 before i, a constant shift d after i, class i itself arbitrary (the teacher never saw it).
    # With a = first class with a non-zero offset, the shifted run starts at a or a + 1, and i is ls[a - 1] or ls[a].
    a = next((k for k, l in enumerate(ls) if offsets[l] != 0), len(ls))
    for start in (a, a + 1):
        tail = {offsets[l] for l in ls[start:]}
        if a > 0 and len(tail) == 1 and tail != {0}:
            cands = ls[a - 1:a + 1]
            best = min(cands, key=lambda l: conf[l])
            out["shift"] = {"offset": tail.pop(), "class_index": best, "pid": pids_by_label[best],
                            "candidates": [(l, pids_by_label[l], round(conf[l], 1)) for l in cands]}
            break
    return out


@torch.no_grad()
def run(teacher, ds: VeRiDataset, n: int = 2000, batch: int = 32, device: str = "cpu") -> dict:
    per_class = defaultdict(list)
    for i, l in enumerate(ds.labels):
        per_class[l].append(i)
    m = max(1, -(-n // len(per_class)))
    idx = []
    for ids in per_class.values():  # m images per class, evenly spaced
        idx += [ids[j] for j in np.unique(np.linspace(0, len(ids) - 1, min(m, len(ids))).astype(int))]
    idx.sort()
    labels, preds, top = [], [], []
    for s in range(0, len(idx), batch):
        items = [ds[i] for i in idx[s:s + batch]]
        _, logits = teacher(torch.stack([it[0] for it in items]).to(device))
        v, a = logits.max(1)
        labels += [it[1] for it in items]
        preds += a.cpu().tolist()
        top += v.cpu().tolist()
    pids_by_label = {l: p for p, l in ds.pid_map.items()}
    res = analyse(labels, preds, top, pids_by_label)
    res.update(num_images=len(idx), num_classes_ours=ds.num_classes, num_classes_teacher=teacher.num_classes)
    return res


def report(res: dict) -> str:
    items = sorted(res["histogram"].items(), key=lambda kv: -kv[1])
    hist, top = dict(items[:10]), (" (10 most frequent of %d offsets)" % len(items) if len(items) > 10 else "")
    lines = [f"classes: ours {res['num_classes_ours']}, teacher {res['num_classes_teacher']}; images checked {res['num_images']}",
             f"classes mapping to themselves (row == label): {res['identity']}/{res['classes']}",
             f"offset (row - label) histogram{top}: {hist}",
             f"teacher ID top-1 accuracy: {res['accuracy']:.3f}"]
    sh = res["shift"]
    if sh:
        where = f"teacher rows skip/shift at class index {sh['class_index']} (pid {sh['pid']})"
        detail = f"offset {sh['offset']:+d} after it; candidates (class, pid, mean top logit): {sh['candidates']}"
        if sh["offset"] < 0:
            lines.append(f"{where}: try exclude_pids: [{sh['pid']}]  ({detail})")
        else:  # the teacher has extra rows: our copy lacks an identity the teacher was trained on, nothing to exclude
            lines.append(f"{where}: the teacher has {sh['offset']} extra row(s) here, our train set lacks an identity  ({detail})")
    return "\n".join(lines)


def main(argv=None, teacher=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m distill.check_labels", description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--exclude-pids", type=int, nargs="*", default=[], help="check a candidate exclusion")
    args = ap.parse_args(argv)
    if teacher is None:
        from .teacher import build_teacher_cli

        teacher = build_teacher_cli(args.device)
    ds = VeRiDataset(args.data_root, "train", build_transform({"size": TEACHER_SIZE}, train=False), exclude_pids=args.exclude_pids)
    res = run(teacher, ds, args.n, args.batch, args.device)
    print(report(res))
    return 0 if res["accuracy"] >= 0.5 else 1


if __name__ == "__main__":
    raise SystemExit(main())
