"""Diagnostic: does our train label map line up with the teacher's classifier rows?

    .venv-models/bin/python -m distill.check_labels --data-root /data/VeRi [--n 2000] [--device cuda] [--dump table.json]   # REID_WEIGHTS / REID_REPO env
    ... --label-order numeric --exclude-pids 389        # confirm a candidate: accuracy ~1.0 and exit code 0 when it is right

Data-driven (nothing is assumed about the teacher's training copy): for every train class (by pid) it takes the teacher's MODAL argmax row and its
purity (share of the class's images with that row), prints their statistics, and tests the hypotheses "the rows follow the STRING order
(veri_10 < veri_100 < veri_2, the pinned FastReID code) / the NUMERIC order (plain int pids), with pid p missing (every train pid, or none)":
the expected row of pid q is its rank among the kept pids. Per hypothesis: classes whose modal row equals the expected row, and the image top-1.
The best 3 are printed; when the best explains >= 90% of the classes the exact `--set data.label_order=... --set data.exclude_pids=[...]` is printed,
when none explains 50% the teacher classifier does not match these identities (see the message for what to do). --dump writes the per-class table.
Older single-shift analysis (below) is kept for the plain "one id missing, same order" case.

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
import json
from pathlib import Path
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


def class_table(pids, preds, top_logits, logits=None) -> list[dict]:
    """Per train class, sorted by pid: modal teacher row, purity (share of its images with that row), mean top logit, number of images;
    with `logits` (images x rows) also mean_row_logit = the class's mean logit AT its modal row (used to resolve two pids sharing a row)."""
    pids, preds, top = np.asarray(pids), np.asarray(preds), np.asarray(top_logits)
    table = []
    for pid in sorted(set(pids.tolist())):
        sel = pids == pid
        row, count = Counter(preds[sel].tolist()).most_common(1)[0]
        table.append({"pid": int(pid), "modal_row": int(row), "purity": count / int(sel.sum()), "mean_top_logit": float(top[sel].mean()), "images": int(sel.sum()),
                      **({} if logits is None else {"mean_row_logit": float(logits[sel, row].mean())})})
    return table


def build_map(table: list[dict], n_rows: int, exclude=(), force_extra: int | None = None) -> tuple[dict | None, list[str]]:
    """Per-class modal rows -> label map {"pid_to_row", "excluded_pids"}. Resolves ONE collision (two pids on one row: the pid with the lower
    mean logit at that row is the EXTRA pid the teacher never saw; `force_extra` makes that colliding pid the extra one instead); anything else is not
    guessed. A margin below 1.0 logit gets a WARNING (the two pids look the same to the teacher). -> (map or None, explanation lines)."""
    by_row = defaultdict(list)
    for t in table:
        by_row[t["modal_row"]].append(t)
    pids, mean_purity = len(table), float(np.mean([t["purity"] for t in table]))
    collisions = {r: ts for r, ts in by_row.items() if len(ts) > 1}
    unmapped = [r for r in range(n_rows) if r not in by_row]
    lines = [f"label map: {pids} pids, {n_rows} teacher rows, mean purity {mean_purity:.3f}, {len(by_row)} distinct rows, {len(collisions)} row(s) shared by several pids, "
             f"{len(unmapped)} teacher row(s) no pid maps to"]
    for r, ts in sorted(collisions.items()):
        lines.append(f"  collision at row {r}: " + ", ".join(f"pid {t['pid']} (purity {t['purity']:.2f}, mean logit at the row {t.get('mean_row_logit', float('nan')):.1f})" for t in ts))
    problems = []
    if mean_purity < 0.9:
        problems.append(f"mean purity {mean_purity:.3f} < 0.9: the modal rows are not reliable")
    if len(collisions) > 1 or any(len(ts) != 2 for ts in collisions.values()):
        problems.append("more than one collision (or a row shared by 3+ pids)")
    elif pids - n_rows != len(collisions) or unmapped:
        problems.append(f"{pids} pids vs {n_rows} rows with {len(collisions)} collision(s) and {len(unmapped)} unmapped row(s) does not add up to a single extra pid")
    if problems:
        return None, lines + ["NOT writing a map, nothing is guessed: " + "; ".join(problems) + ". Unmapped rows: " + str(unmapped[:20])]
    excluded = []
    if force_extra is not None and not any(t["pid"] == force_extra for ts in collisions.values() for t in ts):
        colliding = sorted(t["pid"] for ts in collisions.values() for t in ts)
        return None, lines + [f"--force-extra-pid {force_extra} is not one of the colliding pids {colliding}: NOT writing a map"]
    for r, (a, b) in ((r, sorted(ts, key=lambda t: -t["mean_row_logit"])) for r, ts in collisions.items()):
        margin = a["mean_row_logit"] - b["mean_row_logit"]
        if force_extra is not None:
            a, b = (b, a) if a["pid"] == force_extra else (a, b)
        excluded.append(b["pid"])
        if force_extra is not None:
            lines.append(f"  decision at row {r}: FORCED by --force-extra-pid: keep pid {a['pid']} (mean logit {a['mean_row_logit']:.1f}), EXTRA pid {b['pid']} "
                         f"(mean logit {b['mean_row_logit']:.1f}); the automatic choice (margin {margin:.1f}) is overridden")
        else:
            lines.append(f"  decision at row {r}: keep pid {a['pid']} (mean logit {a['mean_row_logit']:.1f}), EXTRA pid {b['pid']} (mean logit {b['mean_row_logit']:.1f}, "
                         f"margin {margin:.1f}): not in the teacher's training set, dropped from train")
            if margin < 1.0:
                lines.append(f"  WARNING: margin {margin:.2f} < 1.0: the decision between pid {a['pid']} and pid {b['pid']} is NOT reliable (both look the same to the teacher). "
                             f"If you know pid {a['pid']} is the one missing from the teacher's training set, swap with: --write-map ... --force-extra-pid {a['pid']} "
                             f"(makes pid {a['pid']} the extra one, pid {b['pid']} keeps the row)")
    ex = set(excluded)
    return {"pid_to_row": {str(t["pid"]): t["modal_row"] for t in table if t["pid"] not in ex}, "excluded_pids": sorted(ex) + [int(p) for p in exclude],
            "n_rows": n_rows, "mean_purity": mean_purity}, lines


def hypotheses(pids, preds, top: int = 3) -> list[dict]:
    """Score "rows follow <order> with pid p missing" for order in string / numeric and p in every train pid or None.
    Expected row of pid q = rank of q among the kept pids in that order. Score: share of the kept classes whose modal row is the expected one
    ("class_score"), and top-1 over the images of kept classes ("image_acc"). -> the `top` best, best first."""
    pids, preds = np.asarray(pids), np.asarray(preds)
    classes = np.array(sorted(set(pids.tolist())))
    img_class = np.searchsorted(classes, pids)
    modal = np.array([Counter(preds[pids == c].tolist()).most_common(1)[0][0] for c in classes])
    out = []
    for order in ("string", "numeric"):
        ranked = sorted(classes.tolist(), key=int if order == "numeric" else (lambda p: f"veri_{p}"))
        pos = np.empty(len(classes), dtype=int)
        pos[np.searchsorted(classes, ranked)] = np.arange(len(classes))
        for e in [None, *range(len(classes))]:
            kept = np.ones(len(classes), dtype=bool) if e is None else classes != classes[e]
            expected = pos if e is None else pos - (pos > pos[e])
            out.append({"order": order, "excluded_pid": None if e is None else int(classes[e]),
                        "class_score": float(((expected == modal) & kept).sum() / kept.sum()),
                        "classes": int(((expected == modal) & kept).sum()), "kept": int(kept.sum()),
                        "image_acc": float(((expected[img_class] == preds) & kept[img_class]).sum() / max(1, kept[img_class].sum()))})
    out.sort(key=lambda h: (-h["class_score"], -h["image_acc"], h["order"] != "string", h["excluded_pid"] is not None))
    return out[:top]


def flags(h: dict) -> str:
    out = f"--set data.label_order={h['order']}"
    return out if h["excluded_pid"] is None else out + f" --set 'data.exclude_pids=[{h['excluded_pid']}]'"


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
    labels, preds, top, pids, all_logits = [], [], [], [], []
    for s in range(0, len(idx), batch):
        items = [ds[i] for i in idx[s:s + batch]]
        _, logits = teacher(torch.stack([it[0] for it in items]).to(device))
        v, a = logits.max(1)
        labels += [it[1] for it in items]
        pids += [ds.pids[i] for i in idx[s:s + batch]]
        all_logits.append(logits.cpu().numpy())
        preds += a.cpu().tolist()
        top += v.cpu().tolist()
    pids_by_label = {l: p for p, l in ds.pid_map.items()}
    res = analyse(labels, preds, top, pids_by_label)
    res.update(label_map_mode=ds.label_map is not None, num_images=len(idx), num_classes_ours=ds.num_classes, num_classes_teacher=teacher.num_classes, label_order=ds.label_order)
    table = res["table"] = class_table(pids, preds, top, np.concatenate(all_logits))
    rows = [t["modal_row"] for t in table]
    res["purity"] = {"mean": float(np.mean([t["purity"] for t in table])), "ge_half": sum(t["purity"] >= 0.5 for t in table),
                     "distinct_rows": len(set(rows)), "injective": len(set(rows)) == len(rows)}
    res["hypotheses"] = hypotheses(pids, preds)
    return res


def hypothesis_lines(res: dict) -> list[str]:
    lines = []
    pu = res["purity"]
    lines.append(f"per class (modal teacher row): mean purity {pu['mean']:.3f}, classes with purity >= 0.5: {pu['ge_half']}/{res['classes']}, "
                 f"distinct modal rows {pu['distinct_rows']}, injective: {pu['injective']}")
    lines.append("first 10 classes by pid (pid, modal row, purity): " + ", ".join(f"({t['pid']}, {t['modal_row']}, {t['purity']:.2f})" for t in res["table"][:10]))
    lines.append(f"hypotheses (rows follow ORDER, pid p missing; now using label_order={res['label_order']}), best 3:")
    for h in res["hypotheses"]:
        lines.append(f"  order={h['order']:<7} missing pid={h['excluded_pid']!s:<5} classes explained {h['classes']}/{h['kept']} ({h['class_score']:.1%}), image top-1 {h['image_acc']:.3f}")
    best = res["hypotheses"][0]
    if best["class_score"] >= 0.9:
        lines.append(f"BEST HYPOTHESIS explains {best['class_score']:.1%} of the classes. Use: {flags(best)}\n"
                     f"  confirm with: python -m distill.check_labels --data-root {res.get('data_root', '<VeRi>')} --label-order {best['order']}"
                     + ("" if best["excluded_pid"] is None else f" --exclude-pids {best['excluded_pid']}") + "  (accuracy ~1.0, exit 0)")
    elif best["class_score"] >= 0.5:
        lines.append(f"Best hypothesis explains only {best['class_score']:.1%} of the classes (partial match, e.g. several missing ids): {flags(best)}")
    elif pu["mean"] >= 0.9:
        lines.append(f"NO string / numeric order explains 50% of the classes (best {best['class_score']:.1%}), but every class is recognised (mean purity {pu['mean']:.3f}): "
                     "the teacher classifier is USABLE, its rows follow a PERMUTED order. Build the exact pid -> row map from the teacher with\n"
                     f"  python -m distill.check_labels --data-root {res.get('data_root', '<VeRi>')} --n 6000 --write-map experiments/label_map.json\n"
                     "and train with --set data.label_map=experiments/label_map.json")
    else:
        lines.append(f"NO hypothesis explains {50}% of the classes (best {best['class_score']:.1%}): the teacher classifier does not match these identities at all "
                     "(string / numeric order, any single missing id): the classifier may be unusable. Check that the FEATURES are fine with "
                     "`python -m distill.eval_veri --model teacher --data-root <VeRi>` (retrieval mAP / rank-1); if they are, train without the teacher's "
                     "classifier: --set loss.weights.logit=0 --set teacher.sanity_min_acc=0 (embedding / relation distillation and the hard-label losses do not use it).")
    return lines


def report(res: dict) -> str:
    items = sorted(res["histogram"].items(), key=lambda kv: -kv[1])
    hist, top = dict(items[:10]), (" (10 most frequent of %d offsets)" % len(items) if len(items) > 10 else "")
    lines = [f"classes: ours {res['num_classes_ours']}, teacher {res['num_classes_teacher']}; images checked {res['num_images']}",
             f"classes mapping to themselves (row == label): {res['identity']}/{res['classes']}",
             f"offset (row - label) histogram{top}: {hist}",
             f"teacher ID top-1 accuracy: {res['accuracy']:.3f}"]
    if res.get("label_map_mode"):  # labels are already teacher rows: the order hypotheses do not apply
        verdict = "confirmed" if res["accuracy"] >= 0.9 else "NOT confirmed"
        lines.append(f"label map {verdict}: accuracy {res['accuracy']:.3f}, {res['classes']} classes, " + ("injective" if res["purity"]["injective"] else "NOT injective (two classes share a row)"))
        return "\n".join(lines)
    if "purity" in res:
        lines += hypothesis_lines(res)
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
    ap.add_argument("--label-order", choices=("string", "numeric"), default="string", help="check a candidate class order (data.label_order)")
    ap.add_argument("--write-map", metavar="PATH", help="write label_map.json (pid -> teacher row, extra pids) built from the teacher's modal rows; use --n 6000")
    ap.add_argument("--force-extra-pid", type=int, help="with --write-map: when two pids share a row, make THIS pid the extra one (overrides the mean-logit decision)")
    ap.add_argument("--label-map", metavar="PATH", help="confirm a label_map.json: labels = its rows, excluded pids dropped (accuracy ~1.0, exit 0)")
    ap.add_argument("--dump", help="write the per-class table (pid, modal row, purity, ...) and the hypotheses to this json")
    args = ap.parse_args(argv)
    if teacher is None:
        from .teacher import build_teacher_cli

        teacher = build_teacher_cli(args.device)
    ds = VeRiDataset(args.data_root, "train", build_transform({"size": TEACHER_SIZE}, train=False), exclude_pids=args.exclude_pids, label_order=args.label_order,
                    label_map=args.label_map)
    res = run(teacher, ds, args.n, args.batch, args.device)
    res["data_root"] = args.data_root
    print(report(res))
    code = 0 if res["accuracy"] >= 0.5 else 1
    if args.write_map:
        lm, lines = build_map(res["table"], teacher.num_classes, args.exclude_pids, args.force_extra_pid)
        print("\n".join(lines))
        if lm is None:
            code = 1
        else:
            lm.update(n=res["num_images"], teacher_weights_sha256=_weights_sha256())
            Path(args.write_map).parent.mkdir(parents=True, exist_ok=True)
            Path(args.write_map).write_text(json.dumps(lm, indent=1) + "\n")
            print(f"label map written: {args.write_map} ({len(lm['pid_to_row'])} pids -> rows, excluded pids {lm['excluded_pids']}). Confirm: "
                  f"python -m distill.check_labels --data-root {args.data_root} --label-map {args.write_map}   (accuracy ~1.0); train with --set data.label_map={args.write_map}")
            code = 0  # the written map is what counts; the accuracy above was measured with the default labels
    if args.dump:
        Path(args.dump).write_text(json.dumps({k: res[k] for k in ("table", "hypotheses", "purity", "histogram", "accuracy", "label_order")}, indent=1, default=str) + "\n")
    return code


def _weights_sha256():
    import hashlib
    import os

    p = os.environ.get("REID_WEIGHTS", "").strip()
    if not p or not Path(p).is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
