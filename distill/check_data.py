"""Does the VeRi-776 folder load the way the trainer expects? No teacher, no GPU.

    .venv-models/bin/python -m distill.check_data --data-root /data/VeRi [--n-decode 200] [--out check_data_out] [--seed 0] [--exclude-pids 389]

Per split (image_train / image_query / image_test): jpg files, parsed files, file names that fail the VeRi regex `<pid>_c<cam>...`
(first 10), junk files (pid -1, skipped), ids, images per id (min / median / max), images per camera; for the train split also the
label count after --exclude-pids and the first / last 5 `pid -> label` pairs of FastReID's relabel (string order, so veri_10 < veri_2:
check by eye that it looks like that). Then:
  - WARNINGS (never change the exit code): counts differ from the official VeRi-776 (train 37,778 images / 576 ids, query 1,678 / 200,
    test 11,579 / 200); the FastReID teacher has 575 classifier rows (576 train ids: use data.exclude_pids, see distill.check_labels);
    query / test ids overlap the train ids; a file name occurs in two splits.
  - consistency ERRORS: a query image with no valid gallery match (same id, other camera: the VeRi protocol removes same-id-same-camera
    entries; expected 0, the queries are listed).
  - decode check: --n-decode random images per split (seeded) through the real VeRiDataset with the EVAL and the TRAIN transform: shape
    (3, 256, 256), float32, finite, 0..255; unreadable / corrupt files are ERRORS and listed; original size min / max.
Other ERRORS: a missing folder, no image in a folder, file names that do not match the regex (the trainer refuses them).
With --out: samples_train.jpg (4 identities x 4 augmented images, one identity per row, captions pid/label/cam), samples_eval.jpg
(4 queries, each followed by its first 3 valid gallery matches, captions pid/cam), report.md, check_data.json.
Exit code 0 without ERRORS, 1 with.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from .data import _NAME, SPLIT_DIRS, TEACHER_SIZE, VeRiDataset, build_transform, load_label_map, train_pid_map

OFFICIAL = {"train": (37778, 576), "query": (1678, 200), "test": (11579, 200)}  # (images, ids) of VeRi-776
TEACHER_CLASSES = 575  # classifier rows of the released FastReID teacher


def scan(directory: Path) -> dict:
    """{"files": n jpgs, "items": [(path, pid, cam0)] usable, "bad": names failing the regex, "junk": n files with pid -1}"""
    files = sorted(directory.glob("*.jpg"))
    items, bad, junk = [], [], 0
    for path in files:
        m = _NAME.match(path.name)
        if m is None:
            bad.append(path.name)
        elif int(m.group(1)) == -1:
            junk += 1
        else:
            items.append((path, int(m.group(1)), int(m.group(2)) - 1))
    return {"files": len(files), "items": items, "bad": bad, "junk": junk}


def stats(items) -> dict:
    per_id = Counter(pid for _, pid, _ in items)
    counts = sorted(per_id.values()) or [0]
    return {"parsed": len(items), "ids": len(per_id), "per_id": {"min": counts[0], "median": statistics.median(counts), "max": counts[-1]},
            "cameras": {f"c{c + 1:03d}": n for c, n in sorted(Counter(c for _, _, c in items).items())}}


def valid_matches(q_items, g_items) -> list[list[int]]:
    """per query: indices of the gallery entries with the same pid and another camera (what the VeRi protocol keeps)."""
    by_pid = defaultdict(list)
    for j, (_, pid, cam) in enumerate(g_items):
        by_pid[pid].append((j, cam))
    return [[j for j, cam in by_pid.get(pid, ()) if cam != qcam] for _, pid, qcam in q_items]


def decode_check(ds_eval, ds_train, n: int, seed: int) -> dict:
    """Run n random images through ds[i] with both transforms; collect failures and the original sizes."""
    rng = random.Random(seed)
    idx = rng.sample(range(len(ds_eval)), min(n, len(ds_eval)))
    failed, sizes = [], []
    for i in idx:
        path = ds_eval.paths[i]
        try:
            with Image.open(path) as im:
                sizes.append(im.size)  # (W, H) from the header
            for ds in (ds_eval, ds_train):
                x = ds[i][0]
                if tuple(x.shape) != (3, *TEACHER_SIZE) or x.dtype != torch.float32:
                    raise ValueError(f"shape {tuple(x.shape)} dtype {x.dtype}, expected (3, {TEACHER_SIZE[0]}, {TEACHER_SIZE[1]}) float32")
                if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 255:
                    raise ValueError(f"values not finite or outside 0..255 (min {float(x.min())}, max {float(x.max())})")
        except Exception as exc:  # corrupt / truncated / unexpected: reported, never raised
            failed.append({"file": path.name, "error": f"{type(exc).__name__}: {exc}"})
    out = {"checked": len(idx), "failed": failed}
    if sizes:
        out["size_wh"] = {"min": [min(w for w, _ in sizes), min(h for _, h in sizes)], "max": [max(w for w, _ in sizes), max(h for _, h in sizes)]}
    return out


def _tensor_to_pil(x: torch.Tensor) -> Image.Image:
    return Image.fromarray(x.clamp(0, 255).byte().permute(1, 2, 0).numpy())


def _grid(rows: list[list[tuple[Image.Image, str]]], tile: int = 160) -> Image.Image:
    cap = 14
    width = max(len(r) for r in rows)
    canvas = Image.new("RGB", (width * tile, len(rows) * (tile + cap)), "white")
    draw = ImageDraw.Draw(canvas)
    for r, row in enumerate(rows):
        for c, (img, text) in enumerate(row):
            canvas.paste(img.convert("RGB").resize((tile, tile)), (c * tile, r * (tile + cap)))
            draw.text((c * tile + 2, r * (tile + cap) + tile + 1), text, fill="black")
    return canvas


def write_samples(out: Path, train_ds, query_ds, gallery_ds, matches, seed: int) -> None:
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for i, label in enumerate(train_ds.labels):
        by_label[label].append(i)
    inv = {label: pid for pid, label in train_ds.pid_map.items()}
    rows = []
    for label in rng.sample(sorted(by_label), min(4, len(by_label))):
        pool = by_label[label]
        picks = rng.sample(pool, 4) if len(pool) >= 4 else [rng.choice(pool) for _ in range(4)]
        row = []
        for i in picks:
            x, lab, cam, _ = train_ds[i]  # augmented (train transform)
            row.append((_tensor_to_pil(x), f"pid {inv[lab]} / label {lab} / c{cam + 1:03d}"))
        rows.append(row)
    _grid(rows).save(out / "samples_train.jpg", quality=90)
    ok = [q for q, m in enumerate(matches) if m]
    rows = []
    for q in rng.sample(ok, min(4, len(ok))):
        x, pid, cam, _ = query_ds[q]
        row = [(_tensor_to_pil(x), f"query pid {pid} / c{cam + 1:03d}")]
        for j in matches[q][:3]:
            g, gpid, gcam, _ = gallery_ds[j]
            row.append((_tensor_to_pil(g), f"gallery pid {gpid} / c{gcam + 1:03d}"))
        rows.append(row)
    if rows:
        _grid(rows).save(out / "samples_eval.jpg", quality=90)


def check(data_root, n_decode: int = 200, seed: int = 0, exclude_pids=(), out=None, say=print, label_order: str = "string", label_map=None) -> dict:
    """Run all checks; returns the result dict (keys splits, warnings, errors, ...). `say` receives every report line."""
    root = Path(data_root)
    errors, warnings = [], []
    res = {"data_root": str(root), "exclude_pids": [int(p) for p in exclude_pids], "splits": {}, "warnings": warnings, "errors": errors}
    scans, label_order_arg = {}, label_order
    say(f"VeRi check: {root}  (n_decode={n_decode}, seed={seed}, exclude_pids={list(exclude_pids)})")
    for split, folder in SPLIT_DIRS.items():
        say(f"\n== {folder}")
        d = root / folder
        if not d.is_dir():
            errors.append(f"{folder}: folder not found ({d})")
            say(f"ERROR {errors[-1]}")
            continue
        sc = scans[split] = scan(d)
        st = res["splits"][split] = {"folder": folder, "jpg_files": sc["files"], "junk_pid_minus1": sc["junk"], "bad_names": sc["bad"][:10], "bad_names_total": len(sc["bad"]),
                                     **stats(sc["items"])}
        say(f"jpg files {sc['files']}, parsed {st['parsed']}, junk (pid -1, skipped) {sc['junk']}, names failing the regex {len(sc['bad'])}")
        if sc["bad"]:
            errors.append(f"{folder}: {len(sc['bad'])} file names do not match <pid>_c<cam>...jpg (the trainer refuses them); first 10: {sc['bad'][:10]}")
            say(f"ERROR {errors[-1]}")
        if not sc["items"]:
            errors.append(f"{folder}: no usable image")
            say(f"ERROR {errors[-1]}")
            continue
        say(f"ids {st['ids']}; images per id min / median / max = {st['per_id']['min']} / {st['per_id']['median']} / {st['per_id']['max']}")
        say(f"images per camera: {st['cameras']}")
        want_img, want_ids = OFFICIAL[split]
        if (st["parsed"], st["ids"]) != (want_img, want_ids):
            warnings.append(f"{folder}: {st['parsed']} images / {st['ids']} ids, the official VeRi-776 has {want_img} / {want_ids}")
        if split == "train":
            if label_map is not None:
                lm = load_label_map(label_map)
                unknown = sorted({it[1] for it in sc["items"]} - set(lm["pid_to_row"]) - set(lm["excluded_pids"]))
                if unknown:
                    errors.append(f"{folder}: train pids neither mapped nor excluded in {label_map}: {unknown[:10]}")
                    say(f"ERROR {errors[-1]}")
                kept = [it for it in sc["items"] if it[1] in lm["pid_to_row"]]
                pid_map = {p: lm["pid_to_row"][p] for p in {it[1] for it in kept}}
                say(f"label map {label_map}: excluded pids {lm['excluded_pids']}, {len(sc['items']) - len(kept)} train images dropped, labels = teacher rows 0..{lm['n_rows'] - 1}")
                label_order = "label-map"
            else:
                kept = [it for it in sc["items"] if it[1] not in {int(p) for p in exclude_pids}]
                pid_map = train_pid_map([it[1] for it in kept], label_order)
            pairs = sorted(pid_map.items(), key=lambda kv: kv[1])
            st["labels"] = len(pid_map)
            st["relabel_first5"], st["relabel_last5"] = pairs[:5], pairs[-5:]
            say(f"train labels after exclude_pids: {len(pid_map)} (the teacher has {TEACHER_CLASSES})")
            say(f"relabel ({label_order} order) first 5 pid -> label: " + ", ".join(f"{p} -> {l}" for p, l in pairs[:5]))
            say("relabel last 5 pid -> label: " + ", ".join(f"{p} -> {l}" for p, l in pairs[-5:]))
            if len(pid_map) != TEACHER_CLASSES:
                warnings.append(f"{folder}: {len(pid_map)} train labels, the FastReID teacher expects {TEACHER_CLASSES} classifier rows: set data.exclude_pids "
                                f"(find the pid with `python -m distill.check_labels --data-root {root}`) or distill.train will stop")
    for w in warnings:
        say(f"WARNING {w}")

    # consistency
    if {"train", "query", "test"} <= scans.keys():
        say("\n== consistency")
        ids = {s: {pid for _, pid, _ in scans[s]["items"]} for s in scans}
        for s in ("query", "test"):
            both = sorted(ids[s] & ids["train"])
            if both:
                warnings.append(f"image_{s} ids also in image_train: {len(both)} (first 10: {both[:10]}); VeRi-776 train and query / test ids are disjoint")
                say(f"WARNING {warnings[-1]}")
        where: dict = {}
        for s in scans:
            for p, _, _ in scans[s]["items"]:
                where.setdefault(p.name, set()).add(s)
        qnames = {p.name for p, _, _ in scans["query"]["items"]}
        tnames = {p.name for p, _, _ in scans["test"]["items"]}
        # the VeRi-776 query images are also in image_test: expected; the evaluation drops the query itself (same id and camera)
        expected = {n for n in qnames & tnames if where[n] == {"query", "test"}} if qnames <= tnames else set()
        dup = sorted(n for n, w in where.items() if len(w) > 1 and n not in expected)
        if expected:
            say(f"{len(expected)} query images are also in image_test (VeRi-776: the query set is a subset of the test set; the evaluation drops "
                "the query itself because it has the same id and camera as the gallery entry)")
        if dup:
            warnings.append(f"{len(dup)} file names occur in more than one split (first 10: {dup[:10]})")
            say(f"WARNING {warnings[-1]}")
        matches = valid_matches(scans["query"]["items"], scans["test"]["items"])
        none = [scans["query"]["items"][q][0].name for q, m in enumerate(matches) if not m]
        res["queries_without_valid_match"] = none
        say(f"query images with ZERO valid gallery matches (same id, other camera): {len(none)} of {len(matches)}")
        if none:
            errors.append(f"{len(none)} query images have no valid gallery match (the VeRi protocol skips them; expected 0): {none[:20]}" + (" ..." if len(none) > 20 else ""))
            say(f"ERROR {errors[-1]}")
        missing = sorted(ids["query"] - ids["test"])
        if missing:
            say(f"query ids absent from the gallery: {missing[:20]}")
    else:
        matches = None

    # decode
    say("\n== decode check (eval + train transform)")
    datasets = {}
    ev, tr = build_transform({"size": TEACHER_SIZE}, train=False), build_transform({"size": TEACHER_SIZE}, train=True)
    random.seed(seed)
    torch.manual_seed(seed)
    for split, sc in scans.items():
        if not sc["items"]:
            continue
        ex = exclude_pids if split == "train" else ()
        datasets[split] = (VeRiDataset(root, split, ev, ex, items=sc["items"], label_order=label_order_arg, label_map=label_map),
                          VeRiDataset(root, split, tr, ex, items=sc["items"], label_order=label_order_arg, label_map=label_map))
        dc = res["splits"][split]["decode"] = decode_check(*datasets[split], n_decode, seed)
        say(f"{SPLIT_DIRS[split]}: checked {dc['checked']}, failed {len(dc['failed'])}" + (f", original size (W, H) min {dc['size_wh']['min']} max {dc['size_wh']['max']}" if "size_wh" in dc else ""))
        if dc["failed"]:
            errors.append(f"{SPLIT_DIRS[split]}: {len(dc['failed'])} images unreadable or wrong after the transform: {dc['failed'][:10]}")
            say(f"ERROR {errors[-1]}")

    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        if matches is not None and "train" in datasets and not errors_in_decode(res):
            try:
                write_samples(out, datasets["train"][1], datasets["query"][0], datasets["test"][0], matches, seed)
                say(f"\nsamples written: {out / 'samples_train.jpg'}, {out / 'samples_eval.jpg'}")
            except Exception as exc:  # e.g. a corrupt file that the random decode sample did not hit
                errors.append(f"sample grids could not be written: {type(exc).__name__}: {exc}")
                say(f"ERROR {errors[-1]}")
        (out / "check_data.json").write_text(json.dumps(res, indent=2, default=str) + "\n", encoding="utf-8")
    say(f"\n{len(errors)} ERROR(S), {len(warnings)} warning(s)")
    return res


def errors_in_decode(res: dict) -> bool:
    return any(s.get("decode", {}).get("failed") for s in res["splits"].values())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m distill.check_data", description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", required=True, help="folder with image_train, image_query, image_test")
    ap.add_argument("--n-decode", type=int, default=200, help="random images per split to decode (default 200)")
    ap.add_argument("--out", help="folder for samples_train.jpg, samples_eval.jpg, report.md, check_data.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label-order", choices=("string", "numeric"), default="string", help="train class order (as data.label_order); default string = FastReID's")
    ap.add_argument("--label-map", help="label_map.json (data.label_map): preview the relabel with it; --label-order / --exclude-pids are then ignored")
    ap.add_argument("--exclude-pids", type=int, nargs="*", default=[], help="raw pids dropped from the train split (as data.exclude_pids)")
    args = ap.parse_args(argv)
    lines: list[str] = []

    def say(line: str) -> None:
        lines.append(line)
        print(line, flush=True)

    res = check(args.data_root, args.n_decode, args.seed, args.exclude_pids, args.out, say, args.label_order, args.label_map)
    if args.out:
        (Path(args.out) / "report.md").write_text("# VeRi data check\n\n```\n" + "\n".join(lines) + "\n```\n", encoding="utf-8")
    return 1 if res["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
