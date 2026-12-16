"""Inference and evaluation on the problem set (docs/PROBLEM_REID_V2.md sections 3-6, 5b for the evaluation scope).

  python -m problem_extractor.reid_problem --dataset <out>/problem_set_v2 --encoder module:function --out <dir>

Every crop is embedded once (preprocessing: letterbox only, the crops as stored); embeddings are cached in
<out>/embeddings.npz keyed by crop_uid (= <video_id>/<crop_file>) and by encoder spec + dataset path + a sha256 over
every videos/<id>/meta.json, so a rebuilt dataset cannot reuse a stale cache.

Evaluation is per problem (contract 5b):
- Query = a history track. Query crops = its history crops at or before T (frame <= event frame). Query identity = the
  most frequent identity_id among those crops (ties to the smaller id). A track with no crop at or before T, or with no
  identity on those crops, is not a query and is counted as skipped with its reason.
- Gallery = the candidate tracks of the same problem (one crop each, at T). A candidate is positive for a query when its
  identity_id equals the query identity.
- Score = cosine similarity; query mean = unit(mean(unit(v))) over its crops, query max = best cosine over its crops.
- Kalman gating keeps candidates whose box centre at T is within --gate-radius-px of the track's kalman_pred_box
  (null kalman box = not gated).
- Pairs (for AUC): every (history crop at or before T, candidate crop) of a problem. Positive = both crops have the same
  non-null identity_id; negative = both non-null and different; a pair with a null identity on either crop is excluded and
  counted.

The kit (reid_eval_kit) provides the loader, the encoder loader and the exact AUC; they are imported, not copied.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

KIT = Path(__file__).resolve().parents[1] / "reid_eval_kit"
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))
from reid_data import load_dataset  # noqa: E402
from reid_eval.export import load_callable  # noqa: E402
from reid_eval.metrics import exact_auc  # noqa: E402

GATE_DEFAULT = 100.0
FAR_TARGET = 0.01
MIN_NEG_FOR_TAR = 100  # FAR 1% needs at least 100 negatives to be meaningful
BINS = (("0-5", 0, 5), ("6-10", 6, 10), ("11-15", 11, 15), ("16-31", 16, 31))
VARIANTS = ("mean", "max")
PREPROCESSING = "letterbox (crops as stored, no change)"
Encoder = Callable[[List[np.ndarray]], np.ndarray]
SCOPE_NO_CROP = "no history crop at or before T"
SCOPE_NO_ID = "no identity on history crops at or before T"


@dataclass(frozen=True)
class Crop:
    uid: str
    path: Path
    problem_id: str
    track: str
    kind: str                       # "history" | "candidate"
    identity: Optional[str]         # track identity_id
    frame: int
    bbox: Tuple[float, float, float, float]
    kalman: Optional[Tuple[float, float, float, float]]
    lost: bool
    n_visible: Optional[int]        # None when the crop has no keypoint information
    offset: int = 0                 # frame minus the event frame (<= 0: at or before T)
    crop_identity: Optional[str] = None  # the crop's own identity_id (used for pair labels)


def read_crops(root: Path) -> List[Crop]:
    """Crops of every video in root/videos/<id>/meta.json, joined with the paths the kit loader resolves."""
    paths = {r.crop_uid: r.path for r in load_dataset(root, verbose=False)}
    out: List[Crop] = []
    for mp in sorted((root / "videos").glob("*/meta.json")):
        meta = json.loads(mp.read_text(encoding="utf-8"))
        for t in meta["tracks"]:
            kal = t.get("kalman_pred_box")
            for c in t["crops"]:
                uid = f"{meta['video_id']}/{c['crop_file']}"
                kp = c.get("keypoints")
                out.append(Crop(uid, paths[uid], t["problem_id"], t["track_id"], t["kind"], t["identity_id"],
                                int(c["frame"]), tuple(c["bbox"]), tuple(kal) if kal else None, bool(c["lost"]),
                                int(kp["n_visible"]) if kp else None, int(c["frame_offset_to_event"]),
                                c.get("identity_id")))
    return out


def embed(crops: Sequence[Crop], encode: Encoder, cache: Path, batch: int = 64, key: str = "") -> Dict[str, np.ndarray]:
    """uid -> embedding. The cache (npz: keys, emb, key) is reused only if `key` (encoder spec + dataset) matches; a
    different key is an error, never a silent reuse. Only missing crops are encoded; the cache is written atomically."""
    emb: Dict[str, np.ndarray] = {}
    if cache.is_file():
        with np.load(cache) as z:
            if str(z["key"]) != key:
                raise ValueError(f"{cache} was made for {str(z['key'])!r}, not {key!r}; use a new --out for this encoder/dataset")
            emb = dict(zip(z["keys"].tolist(), z["emb"]))
    todo = [c for c in crops if c.uid not in emb]
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        imgs = []
        for c in chunk:
            img = cv2.imread(str(c.path), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(f"cannot read crop {c.path}")
            imgs.append(img)  # crops are stored letterboxed 224x224: the kit's "letterbox" mode is the image as is
        feats = np.asarray(encode(imgs), dtype=np.float32)
        if feats.ndim != 2 or len(feats) != len(chunk):
            raise ValueError(f"encoder must return (len(images), D); got {feats.shape} for {len(chunk)} images")
        for c, f in zip(chunk, feats):
            emb[c.uid] = f
    if todo:
        keys = sorted(emb)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.stem + ".tmp.npz")
        np.savez(tmp, keys=np.array(keys), emb=np.stack([emb[k] for k in keys]), key=np.array(key))
        os.replace(tmp, cache)
    return emb


def unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def query_score(qvecs: np.ndarray, cvec: np.ndarray, variant: str) -> float:
    """Cosine of candidate and query. mean: unit(mean(unit(v) for the query's crops)); max: best cosine over its crops."""
    cu = unit(cvec)
    if variant == "mean":
        return float(unit(np.mean([unit(v) for v in qvecs], axis=0)) @ cu)
    return float((np.stack([unit(v) for v in qvecs]) @ cu).max())


def centre_dist(box_a, box_b) -> float:
    return float(np.hypot(box_a[0] + box_a[2] / 2 - (box_b[0] + box_b[2] / 2),
                          box_a[1] + box_a[3] / 2 - (box_b[1] + box_b[3] / 2)))


def problem_type(pid: str) -> str:
    m = re.search(r"_(swap|switch|miss_cov|miss_init|miss_ss|precision)_\d+$", pid)
    return m.group(1) if m else "unknown"



def group_problems(crops: Sequence[Crop]) -> Dict[str, Tuple[Dict[str, List[Crop]], List[Crop]]]:
    """problem_id -> ({history track: all its history crops, sorted by frame}, [candidate crops])."""
    probs: Dict[str, Tuple[Dict[str, List[Crop]], List[Crop]]] = defaultdict(lambda: ({}, []))
    for c in sorted(crops, key=lambda c: (c.problem_id, c.track, c.frame)):
        hist, gallery = probs[c.problem_id]
        if c.kind == "history":
            hist.setdefault(c.track, []).append(c)
        elif c.kind == "candidate":
            gallery.append(c)
    return dict(probs)


def query_of(hist: Sequence[Crop]) -> Tuple[Optional[str], List[Crop], Optional[str]]:
    """(scope status or None if a query, query crops at or before T, query identity). Identity = most frequent
    crop identity among those crops (ties: smaller id)."""
    before = [c for c in hist if c.offset <= 0]
    if not before:
        return SCOPE_NO_CROP, [], None
    votes = Counter(c.crop_identity for c in before if c.crop_identity is not None)
    if not votes:
        return SCOPE_NO_ID, before, None
    return None, before, max(votes, key=lambda i: (votes[i], -int(i)))


def evaluate_events(crops: Sequence[Crop], emb: Dict[str, np.ndarray], radius: float) -> List[dict]:
    """One record per history track. Tracks outside the query scope carry `scope` (the reason) and no metrics."""
    rows: List[dict] = []
    for pid, (hist, gallery) in sorted(group_problems(crops).items()):
        for track, all_crops in sorted(hist.items()):
            status, qcrops, qid = query_of(all_crops)
            row = {"problem_id": pid, "type": problem_type(pid), "track": track, "identity": qid,
                   "scope": status or "query", "n_query_crops": len(qcrops), "n_gallery": len(gallery),
                   # lost: any history crop of the track (anywhere in the window) follows a gap
                   "lost": any(c.lost for c in all_crops), "kalman": all_crops[0].kalman is not None}
            if status is None:
                qvecs = np.stack([emb[c.uid] for c in qcrops])
                row["positive_present"] = any(c.crop_identity == qid for c in gallery)
                for variant in VARIANTS:
                    scores = {c.uid: query_score(qvecs, emb[c.uid], variant) for c in gallery}
                    kal = all_crops[0].kalman
                    for gated in (False, True):
                        cand = gallery
                        if gated and kal is not None:
                            cand = [c for c in gallery if centre_dist(c.bbox, kal) <= radius]
                        order = sorted(cand, key=lambda c: (-scores[c.uid], c.track))
                        tag = f"{variant}_{'gated' if gated else 'ungated'}"
                        row[f"top1_{tag}"] = bool(order) and order[0].crop_identity == qid
                        row[f"top3_{tag}"] = any(c.crop_identity == qid for c in order[:3])
            rows.append(row)
    return rows


def pair_table(crops: Sequence[Crop], emb: Dict[str, np.ndarray]) -> List[Tuple[Optional[bool], float, Optional[int]]]:
    """(label, cosine, candidate keypoint bin or None) for every history crop at or before T x candidate crop of a
    problem (same crops as the query). label: True same non-null crop identity, False different non-null, None if either identity is null (excluded)."""
    out: List[Tuple[Optional[bool], float, Optional[int]]] = []
    for pid, (hist, gallery) in sorted(group_problems(crops).items()):
        for qcrops in hist.values():
            for qc in (c for c in qcrops if c.offset <= 0):
                for c in gallery:
                    label = None
                    if qc.crop_identity is not None and c.crop_identity is not None:
                        label = qc.crop_identity == c.crop_identity
                    b = None if c.n_visible is None else next(i for i, (_, lo, hi) in enumerate(BINS)
                                                              if lo <= c.n_visible <= hi)
                    out.append((label, float(unit(emb[qc.uid]) @ unit(emb[c.uid])), b))
    return out


def tar_at_far(pos: np.ndarray, neg: np.ndarray, far: float = FAR_TARGET) -> Optional[dict]:
    """TAR at the threshold where at most far * n_neg negatives score above it. None if there are too few negatives."""
    if len(neg) < MIN_NEG_FOR_TAR or len(pos) == 0:
        return None
    k = int(np.floor(far * len(neg)))
    thr = np.sort(neg)[::-1][k]
    return {"tar": float(np.mean(pos > thr)), "far_achieved": float(np.mean(neg > thr)), "threshold": float(thr)}


def pct(x: Optional[float]) -> str:
    return "n/a" if x is None or x != x else f"{100 * x:.1f}%"


def summarise(rows: List[dict], pairs) -> dict:
    scope = Counter(r["scope"] for r in rows if r["scope"] != "query")
    queries = [r for r in rows if r["scope"] == "query"]
    valid = [r for r in queries if r["positive_present"]]
    res: dict = {"n_history_tracks": len(rows), "skipped_scope": {k: scope.get(k, 0) for k in (SCOPE_NO_CROP, SCOPE_NO_ID)},
                 "n_queries": len(queries), "n_valid": len(valid), "skipped_no_positive": len(queries) - len(valid),
                 "top1": {}, "top3": {}, "lost": {}, "not_lost": {}}
    for variant in VARIANTS:
        for gate in ("ungated", "gated"):
            tag = f"{variant}_{gate}"
            for k in ("top1", "top3"):
                res[k][tag] = float(np.mean([r[f"{k}_{tag}"] for r in valid])) if valid else None
            for name, sel in (("lost", True), ("not_lost", False)):
                sub = [r for r in valid if r["lost"] is sel]
                res[name][tag] = float(np.mean([r[f"top1_{tag}"] for r in sub])) if sub else None
                res[name][f"n_{name}"] = len(sub)
    labelled = [(lab, s, b) for lab, s, b in pairs if lab is not None]
    pos = np.array([s for lab, s, _ in labelled if lab]); neg = np.array([s for lab, s, _ in labelled if not lab])
    res["pairs"] = {"n_pos": len(pos), "n_neg": len(neg), "n_excluded": sum(lab is None for lab, _, _ in pairs),
                    "auc": exact_auc(pos, neg) if len(pos) and len(neg) else None,
                    "tar_at_far_1pct": tar_at_far(pos, neg) if len(pos) and len(neg) else None, "by_bin": {}}
    for i, (name, _, _) in enumerate(BINS):
        bp = np.array([s for lab, s, b in labelled if lab and b == i])
        bn = np.array([s for lab, s, b in labelled if not lab and b == i])
        res["pairs"]["by_bin"][name] = {"n_pos": len(bp), "n_neg": len(bn),
                                        "auc": exact_auc(bp, bn) if len(bp) and len(bn) else None}
    res["pairs"]["by_bin"]["unknown"] = {"n_pairs": sum(1 for lab, _, b in labelled if b is None)}
    return res


def csv_rows(problem_ids: Sequence[str], rows: List[dict]) -> List[dict]:
    out = []
    for pid in problem_ids:
        rs = [r for r in rows if r["problem_id"] == pid and r["scope"] == "query"]
        valid = [r for r in rs if r["positive_present"]]
        rec = {"problem_id": pid, "type": problem_type(pid),
               "n_query": len(rs), "n_gallery": max([r["n_gallery"] for r in rs], default=0),
               "positive_present": f"{len(valid)}/{len(rs)}"}
        for variant in VARIANTS:
            for gate in ("ungated", "gated"):
                tag = f"{variant}_{gate}"
                rec[f"top1_{tag}"] = f"{np.mean([r[f'top1_{tag}'] for r in valid]):.4f}" if valid else ""
        out.append(rec)
    return out


def write_report(out: Path, summary: dict, args: dict, n_crops: int, n_problems: int, dim: int) -> None:
    s = summary
    sk = s["skipped_scope"]
    lines = [
        "# Problem re-ID evaluation (problem_set_v2)", "",
        f"Dataset: `{args['dataset']}`. Encoder: `{args['encoder']}` (dim {dim}). Preprocessing: {PREPROCESSING}. "
        f"Crops embedded: {n_crops}. Problems: {n_problems}. Gate radius: {args['gate_radius_px']} px.", "",
        "## Query scope and event metrics", "",
        "Query = history track; query crops = its crops at or before T; query identity = most frequent crop identity_id "
        "among those crops (ties: smaller id).", "",
        f"History tracks: {s['n_history_tracks']}. Skipped before scoring: {sum(sk.values())} "
        f"({sk[SCOPE_NO_CROP]} '{SCOPE_NO_CROP}', {sk[SCOPE_NO_ID]} '{SCOPE_NO_ID}'). "
        f"Queries: {s['n_queries']}. With a positive candidate (scored): {s['n_valid']}. "
        f"Skipped, no positive candidate: {s['skipped_no_positive']}.", "",
        "| variant | top-1 ungated | top-1 gated | top-3 ungated | top-3 gated |", "|---|---|---|---|---|",
    ]
    for v in VARIANTS:
        lines.append(f"| {v} | {pct(s['top1'][f'{v}_ungated'])} | {pct(s['top1'][f'{v}_gated'])} | "
                     f"{pct(s['top3'][f'{v}_ungated'])} | {pct(s['top3'][f'{v}_gated'])} |")
    lines += ["", "## Breakdown: lost query (any gap in window) vs not, top-1, mean variant", "",
              "| group | n | top-1 ungated | top-1 gated |", "|---|---|---|---|"]
    for name, label in (("lost", "any gap in window"), ("not_lost", "no gap in window")):
        lines.append(f"| {label} | {s[name]['n_' + name]} | {pct(s[name]['mean_ungated'])} | {pct(s[name]['mean_gated'])} |")
    p = s["pairs"]
    auc = "n/a" if p["auc"] is None else f"{p['auc']:.4f}"
    lines += ["", "## Pair metrics (history crops at or before T x candidate crop, per problem; ungated)", "",
              "Pair label: positive = both crops have the same non-null identity_id; negative = both non-null and different; "
              "a pair with a null identity on either crop is excluded.", "",
              f"Positive pairs: {p['n_pos']}. Negative pairs: {p['n_neg']}. Excluded (null identity): {p['n_excluded']}. "
              f"AUC: {auc}.", ""]
    tar = p["tar_at_far_1pct"]
    if tar is None:
        lines.append(f"TAR at FAR 1%: n/a (fewer than {MIN_NEG_FOR_TAR} negatives, or no positives).")
    else:
        lines.append(f"TAR at FAR 1%: {100 * tar['tar']:.1f}% (FAR achieved {100 * tar['far_achieved']:.2f}%).")
    lines += ["", "## Breakdown: visible keypoints of the candidate crop (pairs grouped by candidate bin)", "",
              "| bin | positive pairs | negative pairs | AUC |", "|---|---|---|---|"]
    for name, b in p["by_bin"].items():
        if "auc" not in b:
            lines.append(f"| {name} | - | - | n/a ({b['n_pairs']} pairs) |")
            continue
        a = "n/a" if b["auc"] is None else f"{b['auc']:.4f}"
        lines.append(f"| {name} | {b['n_pos']} | {b['n_neg']} | {a} |")
    lines += ["", "## Definitions", "",
              "- Query: a history track with at least one crop at or before T and a query identity. Query crops are "
              "only those at or before T (frame <= event frame).",
              "- Query identity: most frequent identity_id among the query crops (ties: smaller id).",
              "- Candidate identity: its crop identity_id (one crop per candidate). A candidate with no identity is in the "
              "gallery but never a positive.",
              "- Positive present: a gallery candidate with the query identity. Queries without one are skipped (counted).",
              "- Lost (report label 'any gap in window'): any history crop of the track, anywhere in the window (before or "
              "after T), has lost = true. This is not the contract's per-crop definition.",
              "- Gating: candidate box centre at T within the radius of the track's kalman_pred_box; null kalman = not gated. "
              "A gate that removes every candidate is a miss.",
              "- Score mean = cosine(unit(mean of the unit-normalised query crops), candidate); max = best cosine over the "
              "query crops.",
              "- Pair AUC uses per-crop identity labels and the same history crops as the query (at or before T). "
              "Keypoint bins use the candidate crop.",
              "- event_results.csv: top-1 per problem, pooled over its scored queries (top-3 is in this report only).", "",
              "## Not verified", "",
              "- Accuracy of any real encoder. The dummy encoder only tests the pipeline: the synthetic video encodes the "
              "frame index in its grey level, so colour features track the frame number.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def meta_digest(dataset: Path) -> str:
    """sha256 over the path and bytes of every videos/<id>/meta.json, in sorted order."""
    h = hashlib.sha256()
    for f in sorted(dataset.glob("videos/*/meta.json")):
        h.update(f.relative_to(dataset).as_posix().encode() + b"\0")
        h.update(f.read_bytes())
    return h.hexdigest()


def run(dataset: Path, encode: Encoder, out: Path, gate_radius: float = GATE_DEFAULT, batch: int = 64,
        encoder_name: str = "callable", device: str = "cpu") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    crops = read_crops(dataset)
    if not crops:
        raise SystemExit(f"no crops in {dataset}/videos/*/meta.json (empty problem set)")
    key = json.dumps({"encoder": encoder_name, "dataset": str(dataset.resolve()),
                      "meta_sha256": meta_digest(dataset)}, sort_keys=True)
    emb = embed(crops, encode, out / "embeddings.npz", batch, key)
    dim = len(next(iter(emb.values())))
    rows = evaluate_events(crops, emb, gate_radius)
    pairs = pair_table(crops, emb)
    summary = summarise(rows, pairs)
    problem_ids = sorted({c.problem_id for c in crops})
    args = {"dataset": str(dataset), "encoder": encoder_name, "gate_radius_px": gate_radius, "batch": batch,
            "device": device, "preprocessing": "letterbox", "query_scope": "history crops with frame <= T",
            "pair_scope": "same history crops as the query (frame <= T)",
            "lost_definition": "any gap in window (not the contract per-crop rule)", "dim": dim, "n_crops": len(crops),
            "n_problems": len(problem_ids)}
    write_report(out, summary, args, len(crops), len(problem_ids), dim)
    recs = csv_rows(problem_ids, rows)
    with open(out / "event_results.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()) if recs else ["problem_id"])
        w.writeheader()
        w.writerows(recs)
    (out / "config.yaml").write_text(yaml.safe_dump(args), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="problem_extractor.reid_problem")
    ap.add_argument("--dataset", required=True, type=Path, help="<out>/problem_set_v2")
    ap.add_argument("--encoder", required=True, help="module:function or path/to/file.py:function")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default=None, choices=["cpu", "cuda"],
                    help="default: REID_DEVICE from the environment, else cpu. cpu hides CUDA (CUDA_VISIBLE_DEVICES is set empty); "
                         "cuda leaves CUDA_VISIBLE_DEVICES as it is (e.g. CUDA_VISIBLE_DEVICES=2 picks the GPU)")
    ap.add_argument("--gate-radius-px", type=float, default=GATE_DEFAULT)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args(argv)
    device = a.device or os.environ.get("REID_DEVICE", "").strip().lower() or "cpu"
    if device not in ("cpu", "cuda"):
        raise SystemExit(f"device must be cpu or cuda, got {device!r}")
    os.environ["REID_DEVICE"] = device  # the encoder reads it
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the value actually used; config.yaml records the device
    encode = load_callable(a.encoder)
    s = run(a.dataset, encode, a.out, a.gate_radius_px, a.batch, a.encoder, device)
    print(f"queries={s['n_queries']} scored={s['n_valid']} top1_mean_ungated={s['top1']['mean_ungated']} "
          f"top1_mean_gated={s['top1']['mean_gated']} pair_auc={s['pairs']['auc']} out={a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
