#!/usr/bin/env python
"""Self-test of the evaluation kit on synthetic data (no dataset, no model needed): builds a fake dataset, a split and the templates of
three fake models, runs the whole evaluation and the model comparison, and checks the outputs.   python selftest.py [--workdir DIR]"""
import argparse
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

from make_split import main as make_split
from reid_data import group_by_video, load_dataset_with_info
from reid_eval.common import read_json, sha256_file
from reid_eval.metrics import exact_auc
from reid_eval.synthetic import make_fake_dataset, make_fake_templates
from reid_eval.templates import load_video_npz, video_file
from reid_eval.universal import run_all


def brute_auc(p, n, chunk=512):
    """AUC over all (positive, negative) pairs by direct comparison (ties count 1/2). No sorting."""
    total = 0.0
    for k in range(0, len(p), chunk):
        pc = p[k:k + chunk, None]
        total += float(np.sum((pc > n[None, :]) + 0.5 * (pc == n[None, :])))
    return total / (len(p) * len(n))


def template_pair_scores(tdir, vids):
    """Positive and negative similarities of all within-video pairs, recomputed from the raw templates in float64."""
    pos, neg = [], []
    for vid in vids:
        t = load_video_npz(video_file(tdir, "test", vid))
        E = t["emb"].astype(np.float64)
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        S = E @ E.T
        same = t["tracklet_id"][:, None] == t["tracklet_id"][None, :]
        iu = np.triu_indices(len(E), 1)
        pos.append(S[iu][same[iu]])
        neg.append(S[iu][~same[iu]])
    return np.concatenate(pos), np.concatenate(neg)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--quick", action="store_true", help="skip per-site/per-video reports and match sheets")
    a = ap.parse_args(argv)
    work = Path(a.workdir or tempfile.mkdtemp(prefix="reid_eval_selftest_"))
    work.mkdir(parents=True, exist_ok=True)
    print(f"workdir: {work}")
    ds, split_p, templates, out = work / "dataset", work / "splits" / "eval_split_v1.json", work / "templates", work / "results"
    make_fake_dataset(ds, n_videos=24, n_sites=4, tracklets=(4, 5), crops=(12, 16), seed=3)
    make_split(["--data", str(ds), "--n-val", "6", "--n-test", "14", "--out", str(split_p)])
    split = read_json(split_p)
    recs, _ = load_dataset_with_info(ds, split["validation"] + split["test"], verbose=False)
    by = group_by_video(recs)
    sha = sha256_file(split_p)
    for name, mode, noise in (("model_a", "letterbox", 0.20), ("model_a", "unpad_stretch", 0.14), ("model_b", "letterbox", 0.26), ("model_c", "unpad_stretch", 0.32)):
        make_fake_templates(templates / f"{name}__{mode}", split, by, sha, noise=noise, seed=zlib.crc32((name + mode).encode()) % 1000, model_name=name, mode=mode, unique=True)
    res = run_all(ds, templates, out, split_p, per_subset=not a.quick, match_sheets=not a.quick, verbose=False, device="cpu")
    assert set(res["results"]) == {"model_a__unpad_stretch", "model_b__letterbox", "model_c__unpad_stretch"}, res["results"]   # best mode chosen for model_a
    for label, d in res["results"].items():
        assert (d / "v1__all_methods" / "report.md").exists(), label
    assert res["comparison"] and Path(res["comparison"]).exists()
    # ---- metric values, not only files: the exact pooled AUC of model_b (letterbox) equals a brute-force AUC over all its test pairs
    d = res["results"]["model_b__letterbox"]
    headline_auc = read_json(d / "v1" / "summary.json")["headline"]["pooled"]["auc"]["value"]
    acc_dir = d / "v1" / "acc" / "test"
    stored = [np.load(p) for p in sorted(acc_dir.glob("*.npz"))]
    brute_stored = brute_auc(np.concatenate([z["score_pos"] for z in stored]).astype(np.float64),
                             np.concatenate([z["score_neg"] for z in stored]).astype(np.float64))
    assert abs(brute_stored - headline_auc) < 1e-9, ("stored-score AUC", brute_stored, headline_auc)
    assert abs(exact_auc(np.concatenate([z["score_pos"] for z in stored]), np.concatenate([z["score_neg"] for z in stored]))
               - brute_stored) < 1e-9
    p64, n64 = template_pair_scores(templates / "model_b__letterbox", split["test"])
    brute_tpl = brute_auc(p64, n64)
    # float32 rounding of the stored similarities can flip a near-tie: the template recomputation agrees to 1e-6, not 1e-9
    assert abs(brute_tpl - headline_auc) < 1e-6, ("template AUC", brute_tpl, headline_auc)
    print(f"metric check: exact pooled AUC {headline_auc:.10f} = brute force over stored scores ({brute_stored:.10f}) "
          f"and over templates recomputed in float64 ({brute_tpl:.10f})")
    print("results:", out)
    print("comparison:", res["comparison"])
    print("SELFTEST OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
