"""Temporal (lag) evaluation: can the crop of a track at frame T-k be matched to the crops at frame T? (docs/FULL_EVAL.md 4b)

  python -m problem_extractor.temporal_eval --dataset <out_dir>/track_set --templates <work>/templates/<model>__<preproc> --out <dir>
      [--max-lag 60] [--t-step 1] [--d-bins 1 2 5 10 20] [--gate-m 3] [--gate-speed-mps 40] [--no-plots]

For every frame T of a video (every --t-step-th: T % t_step == 0) the queries are all crops at frames T-N..T-1 (lag k = T - frame)
and the gallery is all crops at frame T. Identity = the per-crop identity_id; positive = same non-null identity, negative =
different non-null identity, null on either side excluded. d = distance in metres between the position_road_m of query and
gallery crop (unknown when a position is not reliable). Scopes: all gallery crops, and cross_track (gallery crops of another
hypothesis: the tracker's own continuation removed).

Method (speed and memory). The crops of a video are sorted by frame. For each T ONE matrix product gives the cosines of the
queries (a contiguous index range found by searchsorted) against the gallery (another range); lag, d, d-bin, labels and scopes
are numpy arrays over that block, so there is no Python loop over pairs. Scores are accumulated in histograms of 2000 bins on
[-1, 1] (resolution 0.001) per (scope, label, lag, d-bin): memory is fixed (about 7 MB per scope and label) whatever the number of
pairs, per-video / per-set / total results are plain sums of histograms, and AUC / TAR are computed from them. The AUC counts
a positive and a negative in the same bin as a tie (half); with 0.001 bins the difference to the exact AUC is far below the
rounding of the report (test_temporal_eval compares it to a brute-force loop). TAR at FAR 1 % uses the bin edge, so its FAR is
at most 1 % and its threshold has the same resolution. The exact-array alternative (about 1M pairs per video, 8 bytes each)
was not chosen because a whole test set of 150 videos would need ~1 GB and the histograms are exactly mergeable.
Top-1 is counted per query (a vectorised masked argmax over the block), not from the histograms.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import yaml

from .event_eval import DEFAULT_FPS, clean, load_video, table
from .pipeline import check_out_dir
from .reid_problem import MIN_NEG_FOR_TAR, meta_digest, pct
from reid_eval.common import sha256_file  # noqa: E402  (the kit is on sys.path after the reid_problem import)
from reid_eval.templates import SETS  # noqa: E402

SCOPES = ("all", "cross_track")
GATES = ("none", "dist")
HIST_BINS = 2000
REPORT_LAGS = (1, 2, 5, 10, 20, 30, 45, 60)
MIN_CELL = 20          # heatmap cells with fewer positives or negatives are masked
FAR = 0.01
LAG_GROUPS = ((1, 5), (6, 15), (16, 30), (31, 60))


def dbin_labels(edges: Sequence[float]) -> List[str]:
    e = [f"{x:g}" for x in edges]
    return [f"<{e[0]}"] + [f"{a}-{b}" for a, b in zip(e[:-1], e[1:])] + [f">={e[-1]}", "unknown"]


@dataclass
class Level:
    """Everything accumulated for a video, a split set or the whole dataset (all fields are sums, so levels merge)."""
    n_lag: int
    n_db: int
    hist: Dict[tuple, np.ndarray] = field(default_factory=dict)      # (scope, "pos" | "neg") -> (n_lag * n_db * HIST_BINS,)
    own: np.ndarray = None                                              # (2 [pos, neg], n_lag): labelled own_track pairs
    top: np.ndarray = None                                              # (scope, gate, n_lag, 4 [scored, hit, all positives gated, some gated])
    n_crops: int = 0
    n_frames: int = 0

    def __post_init__(self):
        for sc in SCOPES:
            for lab in ("pos", "neg"):
                self.hist.setdefault((sc, lab), np.zeros(self.n_lag * self.n_db * HIST_BINS, np.int64))
        self.own = np.zeros((2, self.n_lag), np.int64) if self.own is None else self.own
        self.top = np.zeros((len(SCOPES), len(GATES), self.n_lag, 4), np.int64) if self.top is None else self.top

    def add(self, o: "Level") -> None:
        for k in self.hist:
            self.hist[k] += o.hist[k]
        self.own += o.own
        self.top += o.top
        self.n_crops += o.n_crops
        self.n_frames += o.n_frames


def scan_video(crops: dict, emb: dict, fps: float, n_lag: int, t_step: int, edges: Sequence[float], gate_m: float,
               gate_speed: float, flush_at: int = 4_000_000) -> Level:
    """Accumulate the lag evaluation of one video (see the module docstring)."""
    nb = len(edges) + 2
    lvl = Level(n_lag, nb)
    cs = sorted(crops.values(), key=lambda c: (c.frame, c.hypo, c.crop_uid))
    if not cs:
        return lvl
    E = np.stack([emb[c.crop_uid] for c in cs]).astype(np.float32)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    frame = np.array([c.frame for c in cs])
    hypo = np.array([c.hypo for c in cs])
    names = sorted({c.identity for c in cs if c.identity is not None})
    code = {n: i for i, n in enumerate(names)}
    ids = np.array([-1 if c.identity is None else code[c.identity] for c in cs])
    pos = np.array([c.position if c.position is not None else (np.nan, np.nan) for c in cs], float)
    edges_a = np.asarray(edges, float)
    buf = {(sc, lab): [] for sc in SCOPES for lab in ("pos", "neg")}
    pending = 0

    def flush():
        nonlocal pending
        for k, arrs in buf.items():
            if arrs:
                lvl.hist[k] += np.bincount(np.concatenate(arrs), minlength=len(lvl.hist[k]))
                arrs.clear()
        pending = 0

    frames = np.unique(frame)
    lvl.n_crops = len(cs)
    for T in frames[frames % t_step == 0]:
        g0, g1 = np.searchsorted(frame, [T, T + 1])
        q1 = g0
        q0 = np.searchsorted(frame, T - n_lag)
        if q1 == q0:
            continue
        lvl.n_frames += 1
        S = E[q0:q1] @ E[g0:g1].T                                       # (nq, ng): the one matrix product of this T
        nq, ng = S.shape
        lag = (T - frame[q0:q1]).astype(int)                            # 1..n_lag
        qid, gid = ids[q0:q1], ids[g0:g1]
        own = hypo[q0:q1, None] == hypo[None, g0:g1]
        dd = np.hypot(pos[q0:q1, None, 0] - pos[None, g0:g1, 0], pos[q0:q1, None, 1] - pos[None, g0:g1, 1])   # NaN = unknown
        unknown = np.isnan(dd)
        dbin = np.where(unknown, nb - 1, np.searchsorted(edges_a, np.where(unknown, 0.0, dd), side="right"))
        labelled = (qid[:, None] >= 0) & (gid[None, :] >= 0)
        same = qid[:, None] == gid[None, :]
        pos_m, neg_m = labelled & same, labelled & ~same
        sbin = np.clip(((S + 1.0) * (HIST_BINS / 2)).astype(np.int64), 0, HIST_BINS - 1)
        key = ((lag - 1)[:, None] * nb + dbin) * HIST_BINS + sbin
        for si, sc in enumerate(SCOPES):
            keep = np.ones_like(own) if sc == "all" else ~own
            for lab, m in (("pos", pos_m), ("neg", neg_m)):
                k = key[m & keep]
                buf[(sc, lab)].append(k)
                pending += len(k)
            # top-1: candidates = the gallery crops of the scope (null identities compete, never positive)
            pos_sc = pos_m & keep
            scored = pos_sc.any(1)
            gate_ok = unknown | (dd <= (gate_m + gate_speed * lag / fps)[:, None])
            for gi, gate in enumerate(GATES):
                allowed = keep if gate == "none" else keep & gate_ok
                j = np.where(allowed, S, -np.inf).argmax(1)
                hit = scored & allowed.any(1) & pos_sc[np.arange(nq), j]
                pos_left = (pos_sc & allowed).sum(1)                    # positives that survive the gate
                for col, m in enumerate((scored, hit, scored & (pos_left == 0), scored & (pos_left > 0) & (pos_left < pos_sc.sum(1)))):
                    lvl.top[si, gi, :, col] += np.bincount(lag[m] - 1, minlength=n_lag)
        own_lag = np.broadcast_to((lag - 1)[:, None], own.shape)
        lvl.own[0] += np.bincount(own_lag[pos_m & own], minlength=n_lag)
        lvl.own[1] += np.bincount(own_lag[neg_m & own], minlength=n_lag)
        if pending >= flush_at:
            flush()
    flush()
    return lvl


def own_speed(crops: dict, fps: float) -> dict:
    """Median own-track speed in m/s: consecutive crops of one hypothesis that both have a reliable position, d / frame gap * fps."""
    cs = sorted((c for c in crops.values() if c.position is not None), key=lambda c: (c.hypo, c.frame))
    v = [float(np.hypot(b.position[0] - a.position[0], b.position[1] - a.position[1])) / (b.frame - a.frame) * fps
         for a, b in zip(cs, cs[1:]) if a.hypo == b.hypo and b.frame > a.frame]
    return {"median_speed_mps": float(np.median(v)) if v else None, "speed_n": len(v)}


# ---------------------------------------------------------------- metrics from histograms

def auc_hist(p: np.ndarray, n: np.ndarray) -> np.ndarray:
    """AUC from score histograms over the last axis (a positive and a negative in one bin count half). NaN if a class is empty."""
    P, N = p.sum(-1), n.sum(-1)
    below = np.cumsum(n, -1) - n
    with np.errstate(invalid="ignore", divide="ignore"):
        return (p * (below + n / 2)).sum(-1) / (P * N)


def tar_hist(p: np.ndarray, n: np.ndarray) -> Optional[dict]:
    """TAR at the lowest bin edge where at most FAR of the negatives score above it; None under MIN_NEG_FOR_TAR negatives."""
    P, N = int(p.sum()), int(n.sum())
    if N < MIN_NEG_FOR_TAR or P == 0:
        return None
    above = N - np.cumsum(n)                                           # negatives in bins above bin b
    b = int(np.argmax(above <= int(np.floor(FAR * N))))
    return {"tar": float((P - np.cumsum(p)[b]) / P), "far_achieved": float(above[b] / N)}


def stats(p: np.ndarray, n: np.ndarray) -> dict:
    P, N = int(p.sum()), int(n.sum())
    a = float(auc_hist(p, n)) if P and N else None
    return {"n_pos": P, "n_neg": N, "pos_rate": P / (P + N) if P + N else None, "auc": a, "tar_at_far_1pct": tar_hist(p, n)}


def top1_stats(top: np.ndarray) -> dict:
    """top: (gate, 4) = [scored, hit, all positives gated out, some positives gated out]."""
    return {g: {"n_scored": int(top[i, 0]), "n_hit": int(top[i, 1]), "n_all_pos_gated": int(top[i, 2]),
                "n_some_pos_gated": int(top[i, 3]), "top1": float(top[i, 1] / top[i, 0]) if top[i, 0] else None}
            for i, g in enumerate(GATES)}


def summarise(lvl: Level, cells: bool = True) -> dict:
    """{scope: {overall, per_lag [lag 1..N], per_dbin [bins], per_cell [[lag][bin]]}} and the own_track counts."""
    N, nb = lvl.n_lag, lvl.n_db
    out: dict = {"n_crops": lvl.n_crops, "n_frames": lvl.n_frames, "scopes": {}}
    for si, sc in enumerate(SCOPES):
        p = lvl.hist[(sc, "pos")].reshape(N, nb, HIST_BINS)
        n = lvl.hist[(sc, "neg")].reshape(N, nb, HIST_BINS)
        res = {"overall": {**stats(p.sum((0, 1)), n.sum((0, 1))), "top": top1_stats(lvl.top[si].sum(1))},
               "per_lag": [{"lag": k + 1, **stats(p[k].sum(0), n[k].sum(0)), "top": top1_stats(lvl.top[si, :, k]),
                            "own_pos": int(lvl.own[0, k]), "own_neg": int(lvl.own[1, k])} for k in range(N)],
               "per_dbin": [stats(p[:, d].sum(0), n[:, d].sum(0)) for d in range(nb)]}
        if cells:
            res["per_cell"] = [[stats(p[k, d], n[k, d]) for d in range(nb)] for k in range(N)]
        out["scopes"][sc] = res
    out["own_track_pairs"] = {"pos": int(lvl.own[0].sum()), "neg": int(lvl.own[1].sum())}
    return out


# ---------------------------------------------------------------- report, csv, plots

def f4(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def tar_str(t: Optional[dict]) -> str:
    return "n/a" if t is None else pct(t["tar"])


def prate(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{100 * x:.2f}%"


def top_str(t: dict) -> str:
    return "n/a" if t["top1"] is None else f"{pct(t['top1'])} (n={t['n_scored']})"


def lag_rows(per_lag: List[dict], lags: Sequence[int]) -> List[list]:
    rows = []
    for k in lags:
        if k > len(per_lag):
            continue
        r = per_lag[k - 1]
        rows.append([k, r["n_pos"], r["n_neg"], prate(r["pos_rate"]), f4(r["auc"]), tar_str(r["tar_at_far_1pct"]),
                     top_str(r["top"]["none"]), top_str(r["top"]["dist"])])
    return rows


def write_report(out: Path, res: dict, cfg: dict) -> None:
    tot = res["total"]
    N = cfg["max_lag"]
    lag_head = ["lag", "pos", "neg", "pos rate", "pair AUC", "TAR@FAR 1%", "top-1 no gate", "top-1 distance gate"]
    L = [
        "# Temporal (lag) evaluation: crop at T-k against the crops at T", "",
        f"Dataset: `{cfg['dataset']}`. Templates: `{cfg['templates']}` (manifest sha256 `{cfg['manifest_sha256'][:12]}`). "
        f"Lags 1..{N}, every {cfg['t_step']} frame(s) T. Videos evaluated: {len(res['videos_evaluated'])} "
        f"(validation {res['per_set_videos'].get('validation', 0)}, test {res['per_set_videos'].get('test', 0)}); "
        f"without a template, skipped: {len(res['videos_skipped'])}"
        + (f" ({', '.join(res['videos_skipped'])})" if res["videos_skipped"] else "") + ".", "",
        f"Crops: {tot['n_crops']}. Frames T with queries: {tot['n_frames']}. Own-track labelled pairs (the same hypothesis, only in "
        f"scope `all`): {tot['own_track_pairs']['pos']} positive, {tot['own_track_pairs']['neg']} negative.", "",
        "Scores are accumulated in histograms of 2000 bins on [-1, 1] (resolution 0.001): AUC counts a positive and a negative "
        "in the same bin as a tie, TAR uses the bin edge. Every rate shows its n.", "",
        "The headline for re-linking is `cross_track` (the tracker's own continuation removed). Distance gate: candidates with "
        f"d <= {cfg['gate_m']} m + {cfg['gate_speed_mps']} m/s x k / fps (unknown d is not gated)."]
    for sc in SCOPES:
        s = tot["scopes"][sc]
        L += ["", f"## Scope {sc}: by lag (all videos)", "",
              f"Overall: {s['overall']['n_pos']} positive and {s['overall']['n_neg']} negative pairs, AUC {f4(s['overall']['auc'])}, "
              f"TAR@FAR 1% {tar_str(s['overall']['tar_at_far_1pct'])}, top-1 no gate {top_str(s['overall']['top']['none'])}, "
              f"with the distance gate {top_str(s['overall']['top']['dist'])}.", ""]
        L += table(lag_head, lag_rows(s["per_lag"], [k for k in REPORT_LAGS if k <= N]))
    L += ["", "## Distance gate (diagnostic, not the headline)", "",
          "The headline is the ungated cross_track AUC / top-1. The gated top-1 shows what an untuned gate does: a scored query is "
          "a miss with the gate when every candidate is removed or all of its positives are removed (with only some positives removed "
          "it can still be a hit). `n scored` is the same with and without the gate. Ties go to the lowest hypothesis id."]
    for sc in SCOPES:
        rows = []
        for k in [k for k in REPORT_LAGS if k <= N]:
            t = tot["scopes"][sc]["per_lag"][k - 1]["top"]
            d, n0 = t["dist"], t["none"]
            share = lambda x: f"{x} ({pct(x / d['n_scored'])})" if d["n_scored"] else "n/a"
            rows.append([k, d["n_scored"], pct(n0["top1"]) if n0["top1"] is not None else "n/a",
                         pct(d["top1"]) if d["top1"] is not None else "n/a", share(d["n_all_pos_gated"]), share(d["n_some_pos_gated"])])
        L += ["", f"### Scope {sc}", ""]
        L += table(["lag", "n scored", "top-1 no gate", "top-1 gate", "all positives gated out", "only some positives gated out"], rows)
    L += ["", "## Own-track speed and fps per video", "",
          "Median over consecutive crops of one hypothesis with reliable positions of d / frame gap * fps. The distance gate allows "
          f"{cfg['gate_m']} m + {cfg['gate_speed_mps']} m/s x k / fps."]
    L += [""] + table(["video", "set", "fps", "fps from", "median own-track speed (m/s)", "n steps"],
                      [[v["video_id"], v["set"], f"{v['fps']:g}", v["fps_source"],
                        "n/a" if v["median_speed_mps"] is None else f"{v['median_speed_mps']:.1f}", v["speed_n"]] for v in res["videos"]])
    for v in res["videos"]:
        if v["speed_warning"]:
            L += ["", f"WARNING {v['video_id']}: median own-track speed {v['median_speed_mps']:.1f} m/s is above the gate speed "
                      f"{cfg['gate_speed_mps']} m/s: the gate is tighter than the vehicles move; check the video fps."]
    for sc in SCOPES:
        s = tot["scopes"][sc]
        L += ["", f"## Scope {sc}: by distance d between the two crops (all lags)", ""]
        L += table(["d (m)", "pos", "neg", "pos rate", "pair AUC", "TAR@FAR 1%"],
                   [[cfg["dbins"][i], r["n_pos"], r["n_neg"], prate(r["pos_rate"]), f4(r["auc"]), tar_str(r["tar_at_far_1pct"])]
                    for i, r in enumerate(s["per_dbin"])])
    L += ["", "## Totals per split set", ""]
    rows = []
    for name, m in res["sets"].items():
        for sc in SCOPES:
            s = m["scopes"][sc]
            lag1, lagN = s["per_lag"][0], s["per_lag"][-1]
            rows.append([name, sc, s["overall"]["n_pos"], s["overall"]["n_neg"], f4(s["overall"]["auc"]),
                         tar_str(s["overall"]["tar_at_far_1pct"]), top_str(s["overall"]["top"]["none"]),
                         top_str(s["overall"]["top"]["dist"]), f"{f4(lag1['auc'])} (pos {lag1['n_pos']})",
                         f"{f4(lagN['auc'])} (pos {lagN['n_pos']})"])
    L += table(["set", "scope", "pos", "neg", "pair AUC", "TAR@FAR 1%", "top-1 no gate", "top-1 distance gate", "AUC lag 1",
                f"AUC lag {N}"], rows)
    L += ["", "## Definitions", "",
          "- Query = one crop at frame T-k (every crop of that frame); gallery = all crops at frame T of the same video. "
          "Identity = the per-crop identity_id; null on either side excludes the pair.",
          "- d = Euclidean distance in metres between the position_road_m of the two crops; `unknown` when either position is not "
          f"reliable. Bins (lower edge inclusive, upper exclusive): {', '.join(cfg['dbins'])}.",
          "- Scopes: `all` = every gallery crop; `cross_track` = gallery crops of another hypothesis than the query's.",
          "- Pair AUC / TAR / positive rate = positives / (positives + negatives): per lag, per d-bin and per (lag, d-bin) cell "
          "(per_cell.csv).",
          "- Top-1 is per query: scored when the gallery (of the scope) has a candidate with the query's identity; hit when the "
          "best cosine candidate has it. Candidates without identity compete and are never positive. With the distance gate a "
          "query whose candidates are all removed, or whose positives are all removed, is a miss (n scored does not change); ties go "
          "to the lowest hypothesis id. The gated top-1 is a diagnostic, the headline is the ungated cross_track. Top-1 is given per "
          "lag and overall, not per d-bin.",
          "- A cell with few positives says nothing about re-ID; the heatmap masks cells with fewer than "
          f"{MIN_CELL} positives or negatives.",
          "- d is a physical constraint: small d and small lag are easy, and the hard negatives are the other vehicles close by.", ""]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")


def csv_write(path: Path, rows: List[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["empty"], restval="")
        w.writeheader()
        w.writerows(rows)


def flat(s: dict) -> dict:
    t = s["tar_at_far_1pct"]
    return {"n_pos": s["n_pos"], "n_neg": s["n_neg"], "pos_rate": s["pos_rate"], "auc": s["auc"],
            "tar_at_far_1pct": None if t is None else t["tar"], "far_achieved": None if t is None else t["far_achieved"]}


def top_cols(top: dict) -> dict:
    out = {}
    for g in GATES:
        out.update({f"top1_{g}": top[g]["top1"], f"n_scored_{g}": top[g]["n_scored"]})
    return out


def write_csvs(out: Path, res: dict, dbins: List[str]) -> None:
    lag_rows_, db_rows, cell_rows, set_rows = [], [], [], []
    for name, m in {"total": res["total"], **res["sets"]}.items():
        for sc, s in m["scopes"].items():
            for r in s["per_lag"]:
                lag_rows_.append({"set": name, "scope": sc, "lag": r["lag"], **flat(r), **top_cols(r["top"]),
                                  "own_pos": r["own_pos"], "own_neg": r["own_neg"]})
            for i, r in enumerate(s["per_dbin"]):
                db_rows.append({"set": name, "scope": sc, "d_bin": dbins[i], **flat(r)})
            for k, row in enumerate(s["per_cell"]):
                for i, r in enumerate(row):
                    cell_rows.append({"set": name, "scope": sc, "lag": k + 1, "d_bin": dbins[i], **flat(r)})
            set_rows.append({"set": name, "scope": sc, **flat(s["overall"]), **top_cols(s["overall"]["top"]),
                             "auc_lag1": s["per_lag"][0]["auc"], f"auc_lag{len(s['per_lag'])}": s["per_lag"][-1]["auc"]})
    csv_write(out / "per_lag.csv", lag_rows_)
    csv_write(out / "per_dbin.csv", db_rows)
    csv_write(out / "per_cell.csv", cell_rows)
    csv_write(out / "per_set.csv", set_rows)
    csv_write(out / "per_video.csv", [
        {"video_id": v["video_id"], "set": v["set"], "n_crops": v["n_crops"], "n_frames": v["n_frames"], "seconds": v["seconds"],
         "scope": sc, **flat(s["overall"]), **top_cols(s["overall"]["top"]), "auc_lag1": s["per_lag"][0]["auc"],
         f"auc_lag{len(s['per_lag'])}": s["per_lag"][-1]["auc"]}
        for v in res["videos"] for sc, s in v["scopes"].items()])


def masked_auc_grid(per_cell: List[List[dict]], min_cell: int = MIN_CELL) -> np.ndarray:
    """(lag, d-bin) grid of AUC; NaN (drawn grey) where the cell has fewer than min_cell positives or negatives."""
    return np.array([[np.nan if c["auc"] is None or c["n_pos"] < min_cell or c["n_neg"] < min_cell else c["auc"] for c in row]
                     for row in per_cell], float)


def plots(out: Path, res: dict, dbins: List[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from reid_eval.plots import BLUE, GREY, INK2, ORANGE, SEQ, _style
    (out / "plots" / "per_video").mkdir(parents=True, exist_ok=True)
    COL = {"all": ORANGE, "cross_track": BLUE}
    tot = res["total"]["scopes"]
    N = len(tot["all"]["per_lag"])
    lags = np.arange(1, N + 1)

    def val(x):
        return np.nan if x is None else x

    def curves(ax, scopes, what, title):
        """Points of a lag with fewer than MIN_CELL positives or negatives are left out; a scope with no point left gets a note.
        Dotted lines on the right (log) axis: the n behind each point (positives, or scored queries for top-1)."""
        low, missing = 1.0, []
        ax2 = ax.twinx()
        for sc in SCOPES:
            per = scopes[sc]["per_lag"]
            few = [r["n_pos"] < MIN_CELL or r["n_neg"] < MIN_CELL for r in per]
            n = np.array([r["n_pos"] if what == "auc" else r["top"]["none"]["n_scored"] for r in per], float)
            ax2.plot(lags, np.where(n > 0, n, np.nan), color=COL[sc], ls=":", lw=0.8, alpha=0.5)
            if all(few):
                missing.append(sc)
                continue
            if what == "auc":
                y = [np.nan if f else val(r["auc"]) for r, f in zip(per, few)]
                ax.plot(lags, y, color=COL[sc], label=sc)
                low = min(low, np.nanmin(y) if not np.all(np.isnan(y)) else 1.0)
            else:
                for g, ls in (("none", "-"), ("dist", "--")):
                    y = [np.nan if f else val(r["top"][g]["top1"]) for r, f in zip(per, few)]
                    ax.plot(lags, y, color=COL[sc], ls=ls, label=f"{sc}, {'no gate' if g == 'none' else 'distance gate'}")
                    low = min(low, np.nanmin(y) if not np.all(np.isnan(y)) else 1.0)
        ax.set_xlabel(f"lag k (frames); lags with < {MIN_CELL} positives or negatives omitted", fontsize=8)
        ax.set_ylabel("pair AUC" if what == "auc" else "query top-1", fontsize=8)
        if np.isfinite(np.concatenate([l.get_ydata() for l in ax2.lines])).any():
            ax2.set_yscale("log")
        ax2.set_ylabel("n (dotted): positives" if what == "auc" else "n (dotted): scored queries", fontsize=7)
        ax2.tick_params(labelsize=7)
        ax.set_title(title, fontsize=9, color=INK2)
        ax.set_ylim(max(0.0, min(0.5, low) - 0.03), 1.02)
        if missing:
            ax.text(0.02, 0.03, f"no {', '.join(missing)} line: no lag has >= {MIN_CELL} positives and negatives", transform=ax.transAxes,
                    fontsize=6.5, color=INK2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, frameon=False, loc="lower left" if not missing else "center left")
        _style(ax)

    for what, name, title in (("auc", "auc_vs_lag.png", "Pair AUC vs lag"), ("top1", "top1_vs_lag.png", "Query top-1 vs lag")):
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        curves(ax, tot, what, title)
        fig.tight_layout()
        fig.savefig(out / "plots" / name, dpi=120)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for ax, sc in zip(axes, SCOPES):
        s = tot[sc]
        pos = np.array([[c["n_pos"] for c in row] for row in s["per_cell"]], float)
        neg = np.array([[c["n_neg"] for c in row] for row in s["per_cell"]], float)
        for (a, b), shade in zip(LAG_GROUPS, np.linspace(0.9, 0.35, len(LAG_GROUPS))):
            sl = slice(a - 1, min(b, N))
            P, Ng = pos[sl].sum(0), neg[sl].sum(0)
            y = np.where(P + Ng > 0, P / np.maximum(P + Ng, 1), np.nan)
            if sc == "cross_track":
                y = np.where(y > 0, y, np.nan)                   # log axis: zero rates are not drawn
            col = SEQ(1 - shade + 0.1)
            ax.plot(range(len(dbins)), y, marker="o", color=col, label=f"lags {a}-{b}")
            for i in range(len(dbins)):
                if np.isfinite(y[i]) and P[i] > 0:
                    ax.annotate(f"{int(P[i])}", (i, y[i]), textcoords="offset points", xytext=(3, 4), fontsize=5.5, color=col)
        ax.set_xticks(range(len(dbins)))
        ax.set_xticklabels(dbins, fontsize=7, rotation=30)
        ax.set_title(f"Positive rate vs d ({sc})", fontsize=9, color=INK2)
        ax.set_xlabel("d (m); numbers at the points = positives" + ("; log axis, zero rates not drawn" if sc == "cross_track" else ""),
                      fontsize=8)
        ax.set_ylabel("positive rate = pos / (pos + neg)", fontsize=8)
        if sc == "cross_track":
            ax.set_yscale("log")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, frameon=False)
        _style(ax)
    fig.tight_layout()
    fig.savefig(out / "plots" / "positive_rate_vs_d.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, sc in zip(axes, SCOPES):
        grid = masked_auc_grid(tot[sc]["per_cell"])
        cmap = SEQ.copy()
        cmap.set_bad(GREY)
        im = ax.imshow(np.ma.masked_invalid(grid), aspect="auto", origin="lower", cmap=cmap, vmin=0.5, vmax=1.0,
                       extent=(-0.5, len(dbins) - 0.5, 0.5, N + 0.5))
        ax.set_xticks(range(len(dbins)))
        ax.set_xticklabels(dbins, fontsize=7, rotation=30)
        ax.set_xlabel("d (m)", fontsize=8)
        ax.set_ylabel("lag k", fontsize=8)
        ax.set_title(f"AUC by lag x d ({sc}); grey = fewer than {MIN_CELL} pos or neg", fontsize=8, color=INK2)
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(out / "plots" / "heatmap_auc_lag_x_d.png", dpi=120)
    plt.close(fig)

    h = res["_hist"]
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.4))
    coarse = 100                                        # 20 histogram bins per plotted bin (0.02 cosine)
    centres = (np.arange(coarse) + 0.5) / (coarse / 2) - 1
    for i, ax in enumerate(axes.ravel()):
        if i >= len(dbins):
            ax.axis("off")
            continue
        for lab, colr in (("pos", BLUE), ("neg", ORANGE)):
            v = h[("cross_track", lab)].reshape(N, len(dbins), HIST_BINS)[:, i].sum(0).astype(float)
            v = v.reshape(coarse, -1).sum(1)
            if v.sum():
                ax.plot(centres, v / v.sum(), color=colr, label=f"{'same vehicle' if lab == 'pos' else 'different'} (n={int(v.sum())})")
        ax.set_title(dbins[i] if dbins[i] == "unknown" else f"d {dbins[i]} m", fontsize=8, color=INK2)
        ax.set_xlabel("cosine score", fontsize=7)
        ax.set_ylabel("share of pairs", fontsize=7)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=6, frameon=False)
        _style(ax)
    fig.suptitle("Cosine score distributions per d-bin (cross_track, all lags, normalised per class)", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "plots" / "score_distributions.png", dpi=120)
    plt.close(fig)

    for v in res["videos"]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
        curves(axes[0], v["scopes"], "auc", f"{v['video_id']} ({v['set']}): pair AUC vs lag")
        curves(axes[1], v["scopes"], "top1", f"{v['video_id']}: query top-1 vs lag")
        fig.tight_layout()
        fig.savefig(out / "plots" / "per_video" / f"{v['video_id']}.png", dpi=110)
        plt.close(fig)


# ---------------------------------------------------------------- run

def run(dataset: Path, templates: Path, out: Path, max_lag: int = 60, t_step: int = 1, d_bins: Sequence[float] = (1, 2, 5, 10, 20),
        gate_m: float = 3.0, gate_speed: float = 40.0, make_plots: bool = True) -> dict:
    dataset, templates, out = Path(dataset), Path(templates), Path(out)
    check_out_dir(out)
    if (out / "report.md").exists():
        raise SystemExit(f"{out / 'report.md'} exists; give a new --out (nothing is overwritten)")
    edges = sorted(float(x) for x in d_bins)
    if not edges or max_lag < 1 or t_step < 1:
        raise SystemExit("need at least one d-bin edge, --max-lag >= 1 and --t-step >= 1")
    tpl_files = {f.stem: (s, f) for s in SETS for f in sorted((templates / s).glob("*.npz"))}
    if not tpl_files:
        raise SystemExit(f"no templates (validation/*.npz, test/*.npz) in {templates}")
    ids = sorted(p.parent.name for p in dataset.glob("videos/*/meta.json"))
    dbins = dbin_labels(edges)
    out.mkdir(parents=True, exist_ok=True)
    total = Level(max_lag, len(dbins))
    sets: Dict[str, Level] = {}
    videos, skipped = [], [v for v in ids if v not in tpl_files]
    for vid in (v for v in ids if v in tpl_files):
        split_name, tfile = tpl_files[vid]
        t0 = time.time()
        meta, crops, emb = load_video(dataset, vid, tfile, f"{split_name}/{vid}")
        fps_meta = (meta.get("crop_params") or {}).get("effective_fps")
        fps = float(fps_meta or DEFAULT_FPS)
        fps_source = "meta effective_fps" if fps_meta else f"default {DEFAULT_FPS:g} (effective_fps missing)"
        speed = own_speed(crops, fps)
        warn = speed["median_speed_mps"] is not None and speed["median_speed_mps"] > gate_speed
        lvl = scan_video(crops, emb, fps, max_lag, t_step, edges, gate_m, gate_speed)
        secs = round(time.time() - t0, 2)
        n_pairs = int(lvl.hist[("all", "pos")].sum() + lvl.hist[("all", "neg")].sum())
        print(f"[temporal] {vid} ({split_name}): {lvl.n_crops} crops, {lvl.n_frames} frames T, {n_pairs} labelled pairs, {secs} s",
              file=sys.stderr, flush=True)
        if warn:
            print(f"[temporal] WARNING {vid}: median own-track speed {speed['median_speed_mps']:.1f} m/s > gate speed {gate_speed:g} m/s "
                  f"(fps {fps:g}, {fps_source}): the gate is tighter than the vehicles move; check the video fps", file=sys.stderr, flush=True)
        videos.append({"video_id": vid, "set": split_name, "seconds": secs, "fps": fps, "fps_source": fps_source, **speed,
                       "speed_warning": bool(warn), **summarise(lvl, cells=False)})
        total.add(lvl)
        sets.setdefault(split_name, Level(max_lag, len(dbins))).add(lvl)
        del meta, crops, emb
    res = {"total": summarise(total), "sets": {k: summarise(v) for k, v in sorted(sets.items())}, "videos": videos,
           "videos_evaluated": [v["video_id"] for v in videos], "videos_skipped": skipped,
           "per_set_videos": {k: sum(v["set"] == k for v in videos) for k in sets}, "d_bins": dbins}
    cfg = {"max_lag": max_lag, "t_step": t_step, "d_bin_edges": edges, "dbins": dbins, "gate_m": gate_m, "gate_speed_mps": gate_speed,
           "plots": make_plots, "hist_bins": HIST_BINS, "scopes": list(SCOPES), "dataset": str(dataset.resolve()),
           "templates": str(templates.resolve()), "manifest_sha256": sha256_file(templates / "manifest.json"),
           "meta_sha256": meta_digest(dataset), "n_videos_evaluated": len(videos), "n_videos_skipped": len(skipped)}
    write_report(out, res, cfg)
    write_csvs(out, res, dbins)
    if make_plots and videos:
        plots(out, {**res, "_hist": total.hist}, dbins)
    (out / "metrics.json").write_text(json.dumps(clean(res), indent=2, default=float), encoding="utf-8")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return clean(res)


def headline(r: dict) -> str:
    """cross_track AUC and ungated top-1 at lag 1 and at the last lag; the gated top-1 only as a diagnostic."""
    s = r["total"]["scopes"]["cross_track"]["per_lag"]
    a, b = s[0], s[-1]
    return (f"cross_track auc_lag1={f4(a['auc'])} top1_lag1={top_str(a['top']['none'])} "
            f"auc_lag{b['lag']}={f4(b['auc'])} top1_lag{b['lag']}={top_str(b['top']['none'])} "
            f"(gated top-1, diagnostic: lag1 {top_str(a['top']['dist'])}, lag{b['lag']} {top_str(b['top']['dist'])})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="problem_extractor.temporal_eval")
    ap.add_argument("--dataset", required=True, type=Path, help="<out_dir>/track_set")
    ap.add_argument("--templates", required=True, type=Path, help="<work>/templates/<model>__<preproc>")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-lag", type=int, default=60)
    ap.add_argument("--t-step", type=int, default=1, help="use the frames T with T %% t_step == 0")
    ap.add_argument("--d-bins", type=float, nargs="+", default=[1, 2, 5, 10, 20], help="bin edges in metres")
    ap.add_argument("--gate-m", type=float, default=3.0, help="distance gate: base distance (m)")
    ap.add_argument("--gate-speed-mps", type=float, default=40.0, help="distance gate: allowed speed (m/s), times k / fps")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    r = run(a.dataset, a.templates, a.out, a.max_lag, a.t_step, a.d_bins, a.gate_m, a.gate_speed_mps, not a.no_plots)
    print(f"{headline(r)} out={a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
