"""VeRi-776 protocol: query vs image_test, cosine distance on L2-normalised features, gallery entries with the same pid AND
the same camera as the query are removed, mAP and CMC@1/5/10.

    .venv-models/bin/python -m distill.eval_veri --model teacher --data-root /data/VeRi            # REID_WEIGHTS / REID_REPO env
    .venv-models/bin/python -m distill.eval_veri --model student --checkpoint experiments/<id>/best.pth --data-root /data/VeRi \
        [--device cuda] [--batch 128] [--flip-test] [--out result.json]

Images are resized to the teacher size (256x256, PIL bicubic); the student wrapper resizes to its own input size.
--flip-test averages the feature of the image and of its horizontal flip (FastReID TEST.FLIP_ENABLED).
Library use: extract_features(encode_fn, dataset, ...), evaluate(distmat, q_pids, g_pids, q_cams, g_cams).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import TEACHER_SIZE, VeRiDataset, build_transform


def evaluate(distmat, q_pids, g_pids, q_cams, g_cams, ranks=(1, 5, 10)) -> dict:
    """distmat (Q, G), smaller = closer. Per query: sort the gallery by distance, drop entries with the same pid and the
    same cam, AP = mean of the precision at each correct hit, CMC = 1 from the first correct hit on. Queries with no
    correct gallery entry left are skipped (and counted). -> {"mAP", "CMC": {rank: value}, "num_valid_queries", "num_queries"}"""
    distmat = np.asarray(distmat)
    q_pids, g_pids, q_cams, g_cams = (np.asarray(a) for a in (q_pids, g_pids, q_cams, g_cams))
    max_rank = max(ranks)
    cmcs, aps = [], []
    for i in range(distmat.shape[0]):
        order = np.argsort(distmat[i], kind="stable")
        keep = ~((g_pids[order] == q_pids[i]) & (g_cams[order] == q_cams[i]))
        match = (g_pids[order][keep] == q_pids[i]).astype(np.float64)
        if not match.any():
            continue
        cmc = np.minimum(np.cumsum(match), 1.0)
        cmcs.append(np.pad(cmc[:max_rank], (0, max(0, max_rank - len(cmc))), constant_values=1.0))
        precision = np.cumsum(match) / (np.arange(len(match)) + 1.0)
        aps.append(float((precision * match).sum() / match.sum()))
    if not aps:
        raise ValueError("no query has a correct match in the gallery after removing same-pid same-camera entries")
    cmc = np.mean(cmcs, axis=0)
    return {"mAP": float(np.mean(aps)), "CMC": {int(r): float(cmc[r - 1]) for r in ranks}, "num_valid_queries": len(aps), "num_queries": int(distmat.shape[0])}


@torch.no_grad()
def extract_features(encode_fn, dataset, batch: int = 128, device: str = "cpu", flip: bool = False, workers: int = 0) -> np.ndarray:
    """encode_fn(x on device) -> (N, D); returns float32 numpy (len(dataset), D), not normalised."""
    feats = []
    for x, *_ in DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=workers):
        x = x.to(device)
        f = encode_fn(x)
        if flip:
            f = (f + encode_fn(x.flip(-1))) / 2
        feats.append(f.float().cpu())
    return torch.cat(feats).numpy()


def distance_matrix(q_feat, g_feat) -> np.ndarray:
    q = torch.nn.functional.normalize(torch.as_tensor(q_feat), dim=1)
    g = torch.nn.functional.normalize(torch.as_tensor(g_feat), dim=1)
    return (1 - q @ g.T).numpy()


def _even(n: int, k: int) -> list[int]:
    """k evenly spaced indices of range(n), ascending (all of them when k >= n)."""
    return list(range(n)) if k >= n else sorted({int(i) for i in np.linspace(0, n - 1, k).round()})


def subset(query: VeRiDataset, gallery: VeRiDataset, max_query=None, max_gallery=None) -> tuple[VeRiDataset, VeRiDataset]:
    """A small protocol-faithful evaluation set: `max_query` evenly spaced queries; the gallery keeps the images of THEIR pids (so every query still
    has matches in other cameras; the -1 junk is a distractor, not a match), cut to `max_gallery` images evenly spaced when that is smaller, topped up with
    evenly spaced other images (distractors) when it is larger. Both None = unchanged."""
    if max_query is None and max_gallery is None:
        return query, gallery
    qi = _even(len(query), max_query or len(query))
    pids = {query.pids[i] for i in qi}
    match = [i for i, p in enumerate(gallery.pids) if p in pids]
    if max_gallery is None:
        gi = match
    elif max_gallery <= len(match):
        gi = [match[i] for i in _even(len(match), max_gallery)]
    else:
        rest = [i for i in range(len(gallery)) if gallery.pids[i] not in pids]
        gi = sorted(match + [rest[i] for i in _even(len(rest), max_gallery - len(match))])
    pick = lambda ds, idx: VeRiDataset(ds.root, ds.split, ds.transform, items=[(ds.paths[i], ds.pids[i], ds.cams[i]) for i in idx])  # noqa: E731
    return pick(query, qi), pick(gallery, gi)


def run(encode_fn, data_root, batch=128, device="cpu", flip=False, workers=0, max_query=None, max_gallery=None) -> dict:
    tf = build_transform({"size": TEACHER_SIZE}, train=False)
    query, gallery = subset(VeRiDataset(data_root, "query", tf), VeRiDataset(data_root, "test", tf), max_query, max_gallery)
    dist = distance_matrix(extract_features(encode_fn, query, batch, device, flip, workers),
                           extract_features(encode_fn, gallery, batch, device, flip, workers))
    res = evaluate(dist, query.pids, gallery.pids, query.cams, gallery.cams)
    res["num_images"] = len(query) + len(gallery)
    return res


def format_result(r: dict) -> str:
    cmc = " ".join(f"R{k}={v * 100:.2f}" for k, v in r["CMC"].items())
    return f"mAP={r['mAP'] * 100:.2f} {cmc} (valid queries {r['num_valid_queries']}/{r['num_queries']})"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(prog="python -m distill.eval_veri", description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=("teacher", "student"), required=True)
    ap.add_argument("--checkpoint", help="student checkpoint (save_student format); teacher uses REID_WEIGHTS / REID_REPO")
    ap.add_argument("--data-root", required=True, help="folder with image_train, image_query, image_test")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--flip-test", action="store_true")
    ap.add_argument("--out", help="json path (default: print only)")
    args = ap.parse_args(argv)
    if args.model == "student":
        if not args.checkpoint:
            ap.error("--model student needs --checkpoint")
        from .models import load_student

        model, _ = load_student(args.checkpoint, args.device)
        encode_fn = model.encode
    else:
        from .teacher import build_teacher_cli

        model = build_teacher_cli(args.device)
        encode_fn = lambda x: model(x)[0]  # noqa: E731
    t0 = time.time()
    result = run(encode_fn, args.data_root, args.batch, args.device, args.flip_test, args.workers)
    result.update(model=args.model, checkpoint=args.checkpoint, flip_test=args.flip_test, seconds=round(time.time() - t0, 1))
    print(format_result(result))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    main()
