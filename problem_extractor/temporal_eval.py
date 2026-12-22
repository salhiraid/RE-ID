"""Temporal (lag) evaluation: can the crop of a track at frame T-k be matched to the crops at frame T? (docs/FULL_EVAL.md 4b)

  python -m problem_extractor.temporal_eval --dataset <out_dir>/track_set --templates <work>/templates/<model>__<preproc> --out <dir>
      [--max-lag 60] [--t-step 1] [--d-bins 1 2 5 10 20] [--gate-m 3] [--gate-speed-mps 40] [--no-plots]
      [--problems-only [--queries involved|all] [--no-sheets] [--sheet-queries 6] [--max-sheets N] [--videos-dir D --annotation-dir D]]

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

--problems-only: the blocks are the swap / switch problems of the video (T = the problem frame; --t-step is ignored). Queries are
the crops at T-k of the problem's hypo_ids (--queries involved: one block per problem) or every crop at T-k (all: each distinct T
once, counted for each type present at T and once in both); the gallery is every crop at T. Levels are kept per problem type
(swap, switch, both) and one row per query goes to per_problem_lag.csv (written per video).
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

from . import event_check, lag_sheets
from .event_eval import DEFAULT_FPS, EVENT_TYPES, SHEET_ERRORS, clean, load_video, no_sheets_line, table
from .inputs import video_index
from .pipeline import check_out_dir
from .reid_problem import MIN_NEG_FOR_TAR, meta_digest, pct
from reid_eval.common import sha256_file  # noqa: E402  (the kit is on sys.path after the reid_problem import)
from reid_eval.templates import SETS  # noqa: E402

SCOPES = ("all", "cross_track")
GATES = ("none", "dist")
HIST_BINS = 2000
REPORT_LAGS = (1, 2, 5, 10, 20, 30, 45, 60)
MIN_CELL = 20          # heatmap cells with fewer positives or negatives are masked
MIN_SCORED = 5         # top-1 curve: lags with fewer scored queries are masked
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
    nq: np.ndarray = None                                               # (n_lag,): queries (crops at T-k), labelled or not
    top: np.ndarray = None                                              # (scope, gate, n_lag, 4 [scored, hit, all positives gated, some gated])
    n_crops: int = 0
    n_frames: int = 0

    def __post_init__(self):
        for sc in SCOPES:
            for lab in ("pos", "neg"):
                self.hist.setdefault((sc, lab), np.zeros(self.n_lag * self.n_db * HIST_BINS, np.int64))
        self.own = np.zeros((2, self.n_lag), np.int64) if self.own is None else self.own
        self.top = np.zeros((len(SCOPES), len(GATES), self.n_lag, 4), np.int64) if self.top is None else self.top
        self.nq = np.zeros(self.n_lag, np.int64) if self.nq is None else self.nq

    def add(self, o: "Level") -> None:
        for k in self.hist:
            self.hist[k] += o.hist[k]
        self.own += o.own
        self.top += o.top
        self.nq += o.nq
        self.n_crops += o.n_crops
        self.n_frames += o.n_frames


def per_query(S: np.ndarray, keep: np.ndarray, pos_m: np.ndarray, neg_m: np.ndarray, dd: np.ndarray) -> dict:
    """Per query of one block and scope: n candidates, has a positive, top-1 hit, rank of the best positive (ties to the lowest
    hypothesis id, as top-1), d to it, cosine of the best positive and of the best negative (NaN when there is none)."""
    ar = np.arange(len(S))
    cand = np.where(keep, S, -np.inf)
    pos_sc, neg_sc = pos_m & keep, neg_m & keep
    jp = np.where(pos_sc, S, -np.inf).argmax(1)
    sp = S[ar, jp]
    has = pos_sc.any(1)
    ahead = (cand > sp[:, None]) | ((cand == sp[:, None]) & (np.arange(S.shape[1])[None, :] < jp[:, None]))
    return {"n_gallery": keep.sum(1), "has_positive": has, "top1": has & pos_sc[ar, cand.argmax(1)],
            "rank": np.where(has, 1 + ahead.sum(1), 0), "d": np.where(has, dd[ar, jp], np.nan), "cos_pos": np.where(has, sp, np.nan),
            "cos_neg": np.where(neg_sc.any(1), np.where(neg_sc, S, -np.inf).max(1), np.nan)}


class Scanner:
    """The crops of one video as arrays sorted by frame; `block(key, T, q)` scores the queries q (a slice or an index array of
    the sorted crops) against the gallery at frame T into the Level `key` (see the module docstring for the method)."""

    def __init__(self, crops: dict, emb: dict, fps: float, n_lag: int, edges: Sequence[float], gate_m: float, gate_speed: float,
                 flush_at: int = 4_000_000):
        self.fps, self.n_lag, self.gate_m, self.gate_speed, self.flush_at = fps, n_lag, gate_m, gate_speed, flush_at
        self.edges = np.asarray(edges, float)
        self.nb = len(edges) + 2
        self.cs = sorted(crops.values(), key=lambda c: (c.frame, c.hypo, c.crop_uid))
        cs = self.cs
        self.E = np.stack([emb[c.crop_uid] for c in cs]).astype(np.float32) if cs else np.zeros((0, 1), np.float32)
        self.E /= np.maximum(np.linalg.norm(self.E, axis=1, keepdims=True), 1e-12)
        self.frame = np.array([c.frame for c in cs], int)
        self.hypo = np.array([c.hypo for c in cs], int)
        code = {n: i for i, n in enumerate(sorted({c.identity for c in cs if c.identity is not None}))}
        self.ids = np.array([-1 if c.identity is None else code[c.identity] for c in cs], int)
        self.pos = np.array([c.position if c.position is not None else (np.nan, np.nan) for c in cs], float).reshape(-1, 2)
        self.levels: Dict[object, Level] = {}
        self.buf: dict = {}
        self.pending = 0
        self.rows: List[dict] = []

    def level(self, key) -> Level:
        return self.levels.setdefault(key, Level(self.n_lag, self.nb))

    def flush(self) -> None:
        for (key, sc, lab), arrs in self.buf.items():
            if arrs:
                h = self.level(key).hist[(sc, lab)]
                h += np.bincount(np.concatenate(arrs), minlength=len(h))
                arrs.clear()
        self.pending = 0

    def finish(self) -> Dict[object, Level]:
        self.flush()
        return self.levels

    def block(self, key, T: int, q, tag: Optional[dict] = None) -> int:
        """Returns the number of queries scored against the gallery (0: no query or no gallery crop at T). `key` is one Level key
        or a list of keys (the block is computed once and added to each Level). With a `tag` (a dict) one row per query is appended
        to self.rows."""
        keys = key if isinstance(key, list) else [key]
        n_lag, nb = self.n_lag, self.nb
        g0, g1 = np.searchsorted(self.frame, [T, T + 1])
        fq = self.frame[q]
        if g1 == g0 or len(fq) == 0:
            return 0
        top_inc = np.zeros((len(SCOPES), len(GATES), n_lag, 4), np.int64)
        S = self.E[q] @ self.E[g0:g1].T                                 # (nq, ng): the one matrix product of this block
        nq = S.shape[0]
        lag = (T - fq).astype(int)                                      # 1..n_lag
        nq_inc = np.bincount(lag - 1, minlength=n_lag)
        qid, gid = self.ids[q], self.ids[g0:g1]
        own = self.hypo[q][:, None] == self.hypo[None, g0:g1]
        pq, pg = self.pos[q], self.pos[g0:g1]
        dd = np.hypot(pq[:, None, 0] - pg[None, :, 0], pq[:, None, 1] - pg[None, :, 1])   # NaN = unknown
        unknown = np.isnan(dd)
        dbin = np.where(unknown, nb - 1, np.searchsorted(self.edges, np.where(unknown, 0.0, dd), side="right"))
        labelled = (qid[:, None] >= 0) & (gid[None, :] >= 0)
        same = qid[:, None] == gid[None, :]
        pos_m, neg_m = labelled & same, labelled & ~same
        sbin = np.clip(((S + 1.0) * (HIST_BINS / 2)).astype(np.int64), 0, HIST_BINS - 1)
        k_all = ((lag - 1)[:, None] * nb + dbin) * HIST_BINS + sbin
        per_scope = {}
        for si, sc in enumerate(SCOPES):
            keep = np.ones_like(own) if sc == "all" else ~own
            for lab, m in (("pos", pos_m), ("neg", neg_m)):
                k = k_all[m & keep]
                for kk in keys:
                    self.buf.setdefault((kk, sc, lab), []).append(k)
                self.pending += len(k)
            # top-1: candidates = the gallery crops of the scope (null identities compete, never positive)
            pos_sc = pos_m & keep
            scored = pos_sc.any(1)
            gate_ok = unknown | (dd <= (self.gate_m + self.gate_speed * lag / self.fps)[:, None])
            for gi, gate in enumerate(GATES):
                allowed = keep if gate == "none" else keep & gate_ok
                j = np.where(allowed, S, -np.inf).argmax(1)
                hit = scored & allowed.any(1) & pos_sc[np.arange(nq), j]
                pos_left = (pos_sc & allowed).sum(1)                    # positives that survive the gate
                for col, m in enumerate((scored, hit, scored & (pos_left == 0), scored & (pos_left > 0) & (pos_left < pos_sc.sum(1)))):
                    top_inc[si, gi, :, col] += np.bincount(lag[m] - 1, minlength=n_lag)
            if tag is not None:
                per_scope[sc] = per_query(S, keep, pos_m, neg_m, dd)
        own_lag = np.broadcast_to((lag - 1)[:, None], own.shape)
        own_inc = np.stack([np.bincount(own_lag[pos_m & own], minlength=n_lag), np.bincount(own_lag[neg_m & own], minlength=n_lag)])
        for kk in keys:
            lvl = self.level(kk)
            lvl.n_frames += 1
            lvl.nq += nq_inc
            lvl.top += top_inc
            lvl.own += own_inc
        if tag is not None:
            for i, ci in enumerate(np.arange(len(self.frame))[q]):
                c = self.cs[ci]
                row = {**tag, "lag": int(lag[i]), "hypo_id": c.hypo, "identity": c.identity, "query_crop_uid": c.crop_uid}
                for sc, a in per_scope.items():
                    nn = lambda x: None if np.isnan(x) else float(x)
                    row.update({f"n_gallery_{sc}": int(a["n_gallery"][i]), f"has_positive_{sc}": int(a["has_positive"][i]),
                                f"top1_{sc}": int(a["top1"][i]) if a["has_positive"][i] else None,
                                f"rank_best_pos_{sc}": int(a["rank"][i]) if a["has_positive"][i] else None,
                                f"d_best_pos_{sc}": nn(a["d"][i]), f"cos_best_pos_{sc}": nn(a["cos_pos"][i]),
                                f"cos_best_neg_{sc}": nn(a["cos_neg"][i])})
                self.rows.append(row)
        if self.pending >= self.flush_at:
            self.flush()
        return nq


def scan_video(crops: dict, emb: dict, fps: float, n_lag: int, t_step: int, edges: Sequence[float], gate_m: float,
               gate_speed: float, flush_at: int = 4_000_000) -> Level:
    """Accumulate the lag evaluation of one video: every frame T with T % t_step == 0, queries = all crops at T-n_lag..T-1."""
    sc = Scanner(crops, emb, fps, n_lag, edges, gate_m, gate_speed, flush_at)
    frames = np.unique(sc.frame)
    for T in frames[frames % t_step == 0]:
        sc.block(None, T, slice(*np.searchsorted(sc.frame, [T - n_lag, T])))
    lvl = sc.finish().get(None) or Level(n_lag, sc.nb)
    lvl.n_crops = len(sc.cs)
    return lvl


def scan_problems(crops: dict, emb: dict, problems: Sequence[dict], fps: float, n_lag: int, edges: Sequence[float], gate_m: float,
                  gate_speed: float, queries: str = "involved", flush_at: int = 4_000_000):
    """The problems-only mode.
    queries = "involved": one block per problem at its frame T, queries = the crops at T-k of the hypotheses in the problem's
    hypo_ids (two problems at one T are two blocks with their own queries; a crop involved in two problems counts once per problem;
    pooled numbers weight a T by the number of problems with involved queries there).
    queries = "all": the block does not depend on the problem, so each distinct T is scored once (all crops at T-k); a T shared by a
    swap and a switch counts for each of its types, `both` counts it once; its rows carry the ids and types of all its problems
    joined by ";".
    Returns ({"swap", "switch", "both": Level}, per-query rows, per-problem status)."""
    sc = Scanner(crops, emb, fps, n_lag, edges, gate_m, gate_speed, flush_at)
    probs = [{**p, "frame": int(p["frame"]), "hypo_ids": [int(h) for h in p["hypo_ids"]]} for p in problems]
    n_at = {}                                                                 # all: T -> number of queries of its block
    if queries == "all":
        for T in dict.fromkeys(p["frame"] for p in probs):
            ps = [p for p in probs if p["frame"] == T]
            types = list(dict.fromkeys(p["type"] for p in ps))
            q0, q1 = np.searchsorted(sc.frame, [T - n_lag, T])
            n_at[T] = sc.block([*types, "both"], T, slice(q0, q1),
                               {"problem_id": ";".join(str(p["problem_id"]) for p in ps), "type": ";".join(types), "T": T})
    status = []
    for p in probs:
        T = p["frame"]
        if queries == "all":
            n = n_at[T]
        else:
            q0, q1 = np.searchsorted(sc.frame, [T - n_lag, T])
            q = np.arange(q0, q1)[np.isin(sc.hypo[q0:q1], p["hypo_ids"])]
            n = sc.block([p["type"], "both"], T, q, {"problem_id": p["problem_id"], "type": p["type"], "T": T})
        reason = "" if n else "no crop at T" if T not in sc.frame else (
            "no crop of the involved hypotheses at T-k" if queries == "involved" else "no crop at T-k")
        status.append({"problem_id": p["problem_id"], "type": p["type"], "frame": T, "hypo_ids": p["hypo_ids"],
                       "n_queries": n, "reason": reason})
    levels = sc.finish()
    for t in (*EVENT_TYPES, "both"):
        sc.level(t)
    levels["both"].n_crops = len(sc.cs)
    return levels, sc.rows, status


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
                            "own_pos": int(lvl.own[0, k]), "own_neg": int(lvl.own[1, k]), "n_queries": int(lvl.nq[k])}
                           for k in range(N)],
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


def problem_lines(res: dict, cfg: dict) -> List[str]:
    """Section "Problems: lag table" (problems-only mode): per type, the lags of REPORT_LAGS, both scopes."""
    N = cfg["max_lag"]
    head = ["scope", "lag", "queries", "scored", "pos", "neg", "pos rate", "pair AUC", "top-1 no gate", "top-1 distance gate"]
    L = ["", "## Problems: lag table", "", f"Check from the labels: {res['event_check_line']}.", "",
         f"Queries: {'the crops at T-k of the hypotheses of the problem (`hypo_ids`)' if cfg['queries'] == 'involved' else 'every crop at T-k'}; "
         "gallery: every crop at T. `queries` = crops at T-k, `scored` = queries whose gallery (of the scope) has a candidate with "
         f"their identity. Headline: `cross_track`. `*` = fewer than {MIN_CELL} positives or negatives (the AUC plot leaves such lags "
         f"out; the top-1 plot leaves out lags with fewer than {MIN_SCORED} scored queries).",
         "", ("Weighting: one block per problem, so pooled positives, AUC and top-1 weight a T by the number of problems with involved "
              "queries there, and a crop involved in two problems is counted once per problem." if cfg["queries"] == "involved" else
              "Weighting: each distinct T is scored once whatever the number of problems there; a T shared by a swap and a switch "
              "counts for each of the two types, `both` counts it once (so swap + switch can exceed both). Problem counts and "
              "`queries` per problem refer to the block of its T.")]
    for g in (*EVENT_TYPES, "both"):
        st = [p for p in res["problem_status"] if g == "both" or p["type"] == g]
        tot = res["total"] if g == "both" else res["by_type"][g]["total"]
        L += ["", f"### {g}: {len(st)} problems, {sum(p['n_queries'] > 0 for p in st)} with at least one query, "
                  f"{sum(r['n_queries'] for r in tot['scopes']['all']['per_lag'])} queries in total (lags 1..{N})", ""]
        rows = []
        for sc in SCOPES:
            for k in [k for k in REPORT_LAGS if k <= N]:
                r = tot["scopes"][sc]["per_lag"][k - 1]
                few = "*" if r["auc"] is not None and (r["n_pos"] < MIN_CELL or r["n_neg"] < MIN_CELL) else ""
                rows.append([sc, k, r["n_queries"], r["top"]["none"]["n_scored"], r["n_pos"], r["n_neg"], prate(r["pos_rate"]),
                             f4(r["auc"]) + few, top_str(r["top"]["none"]), top_str(r["top"]["dist"])])
        L += table(head, rows)
    sh = res["sheets"]
    L += ["", "### Sheets", ""] + [no_sheets_line(sh)] * (not sh["n"])
    if sh["n"]:
        L += [f"{sh['n']} query x gallery sheets in `{sh['dir']}/<video>/<problem_id>.jpg` (index: `{sh['dir']}/<video>/index.md`; rows = up to "
              f"{cfg['sheet_queries']} queries per involved hypothesis, columns = every crop at T, cell = cosine; the legend is on the sheet; a gallery of more than {lag_sheets.MAX_COLS} crops is split in parts `<problem_id>_p2.jpg`, ...)."]
        if sh["dropped"]:
            L += ["", f"`--max-sheets {cfg['max_sheets']}`: {sh['n']} sheets written, {sh['dropped']} dropped by the cap."]
        L += [f"- {v}: {x['n']} sheets" + (f"; {x['dropped']} dropped by --max-sheets" if x["dropped"] else "") + (f"; {x['note']}" if x["note"] else "")
              for v, x in sh["videos"].items() if x["note"] or x["dropped"]]
    L += [f"- {v}: sheets not written ({x['error']})" for v, x in sh["videos"].items() if x.get("error")]
    none = [p for p in res["problem_status"] if p["n_queries"] == 0]
    L += ["", f"### Problems without a query ({len(none)})", ""]
    if none:
        L += table(["video", "problem", "type", "T", "hypo_ids", "reason"],
                   [[p["video_id"], p["problem_id"], p["type"], p["frame"], p["hypo_ids"], p["reason"]] for p in none[:50]])
        if len(none) > 50:
            L += ["", f"... and {len(none) - 50} more (metrics.json, `problem_status`)."]
    else:
        L += ["none"]
    return L


def write_report(out: Path, res: dict, cfg: dict) -> None:
    tot = res["total"]
    N = cfg["max_lag"]
    po = cfg.get("problems_only", False)
    lag_head = ["lag", "pos", "neg", "pos rate", "pair AUC", "TAR@FAR 1%", "top-1 no gate", "top-1 distance gate"]
    L = [
        "# Temporal (lag) evaluation: crop at T-k against the crops at T", "",
        f"Dataset: `{cfg['dataset']}`. Templates: `{cfg['templates']}` (manifest sha256 `{cfg['manifest_sha256'][:12]}`). "
        + (f"Lags 1..{N}, **problems only** (queries: {cfg['queries']}; `--t-step` is ignored in this mode). " if po
           else f"Lags 1..{N}, every {cfg['t_step']} frame(s) T. ")
        + f"Videos evaluated: {len(res['videos_evaluated'])} "
        f"(validation {res['per_set_videos'].get('validation', 0)}, test {res['per_set_videos'].get('test', 0)}); "
        f"without a template, skipped: {len(res['videos_skipped'])}"
        + (f" ({', '.join(res['videos_skipped'])})" if res["videos_skipped"] else "")
        + (f"; no swap or switch problem with a frame, skipped: {len(res['videos_no_problems'])}"
           + (f" ({', '.join(res['videos_no_problems'])})" if res["videos_no_problems"] else "") if po else "") + ".", "",
        f"Crops: {tot['n_crops']}. " + ("Blocks (problem, T) with queries" if po else "Frames T with queries") + f": {tot['n_frames']}. "
        f"Own-track labelled pairs (the same hypothesis, only in "
        f"scope `all`): {tot['own_track_pairs']['pos']} positive, {tot['own_track_pairs']['neg']} negative.", "",
        "Scores are accumulated in histograms of 2000 bins on [-1, 1] (resolution 0.001): AUC counts a positive and a negative "
        "in the same bin as a tie, TAR uses the bin edge. Every rate shows its n.", "",
        "The headline for re-linking is `cross_track` (the tracker's own continuation removed). Distance gate: candidates with "
        f"d <= {cfg['gate_m']} m + {cfg['gate_speed_mps']} m/s x k / fps (unknown d is not gated)."]
    if po:
        L += problem_lines(res, cfg)
    else:
        L += ["", "### Sheets", "", no_sheets_line(res["sheets"])]
    for sc in SCOPES:
        s = tot["scopes"][sc]
        L += ["", f"## Scope {sc}: by lag (all videos" + (", swap and switch together)" if po else ")"), "",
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
    L += ["", "## Definitions", ""]
    if po:
        L += ["- Problems only: one block per swap / switch problem with a frame T (`--t-step` is ignored). Query = one crop at frame "
              "T-k" + (" of a hypothesis in the problem's `hypo_ids`; two problems at one T are two blocks with their own queries, and a "
                       "crop involved in two problems is counted once per problem (pooled numbers weight a T by the number of "
                       "problems with involved queries there)" if cfg["queries"] == "involved" else
                       " (every crop of that frame); each distinct T is scored once, a T shared by a swap and a switch counts for "
                       "both types and once in `both`, and its rows carry the problem ids and types joined by `;`")
              + ". `per_problem_lag.csv` has one row per query (video, problem, type, T, lag, hypothesis, per scope: n gallery, "
              "has positive, top-1, rank / d / cosine of the best positive, cosine of the best negative)."]
    L += ["- Query = one crop at frame T-k; gallery = all crops at frame T of the same video. "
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
    """Problems-only mode (res has by_type): every table has a `type` column (swap, switch, both)."""
    typed = "by_type" in res
    groups = {**{g: (v["total"], v["sets"]) for g, v in res.get("by_type", {}).items()}, "both": (res["total"], res["sets"])}
    lag_rows_, db_rows, cell_rows, set_rows, vid_rows = [], [], [], [], []
    for g, (tot, sets) in groups.items():
        ty = {"type": g} if typed else {}
        for name, m in {"total": tot, **sets}.items():
            for sc, s in m["scopes"].items():
                for r in s["per_lag"]:
                    lag_rows_.append({"set": name, **ty, "scope": sc, "lag": r["lag"], **flat(r), **top_cols(r["top"]),
                                      "own_pos": r["own_pos"], "own_neg": r["own_neg"], "n_queries": r["n_queries"]})
                for i, r in enumerate(s["per_dbin"]):
                    db_rows.append({"set": name, **ty, "scope": sc, "d_bin": dbins[i], **flat(r)})
                for k, row in enumerate(s["per_cell"]):
                    for i, r in enumerate(row):
                        cell_rows.append({"set": name, **ty, "scope": sc, "lag": k + 1, "d_bin": dbins[i], **flat(r)})
                set_rows.append({"set": name, **ty, "scope": sc, **flat(s["overall"]), **top_cols(s["overall"]["top"]),
                                 "auc_lag1": s["per_lag"][0]["auc"], f"auc_lag{len(s['per_lag'])}": s["per_lag"][-1]["auc"]})
        for v in res["videos"]:
            for sc, s in (v if g == "both" else v["types"][g])["scopes"].items():
                vid_rows.append({"video_id": v["video_id"], "set": v["set"], **ty, "n_crops": v["n_crops"], "n_frames": v["n_frames"],
                                 "seconds": v["seconds"], "scope": sc, **flat(s["overall"]), **top_cols(s["overall"]["top"]),
                                 "auc_lag1": s["per_lag"][0]["auc"], f"auc_lag{len(s['per_lag'])}": s["per_lag"][-1]["auc"]})
    csv_write(out / "per_lag.csv", lag_rows_)
    csv_write(out / "per_dbin.csv", db_rows)
    csv_write(out / "per_cell.csv", cell_rows)
    csv_write(out / "per_set.csv", set_rows)
    csv_write(out / "per_video.csv", vid_rows)


def few_lags(per_lag: List[dict], what: str) -> List[bool]:
    """Lags a curve leaves out: AUC with fewer than MIN_CELL positives or negatives, top-1 with fewer than MIN_SCORED scored queries."""
    if what == "auc":
        return [r["n_pos"] < MIN_CELL or r["n_neg"] < MIN_CELL for r in per_lag]
    return [r["top"]["none"]["n_scored"] < MIN_SCORED for r in per_lag]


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
        """Lags with fewer than MIN_CELL positives or negatives (top-1: fewer than MIN_SCORED scored queries) are left out; a scope
        with no point left gets a note.
        Dotted lines on the right (log) axis: the n behind each point (positives, or scored queries for top-1)."""
        low, missing = 1.0, []
        ax2 = ax.twinx()
        for sc in SCOPES:
            per = scopes[sc]["per_lag"]
            few = few_lags(per, what)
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
        ax.set_xlabel(f"lag k (frames); lags with < {MIN_CELL} positives or negatives omitted" if what == "auc"
                      else f"lag k (frames); lags with < {MIN_SCORED} scored queries omitted", fontsize=8)
        ax.set_xlim(1, max(N, 2))
        ax.set_ylabel("pair AUC" if what == "auc" else "query top-1", fontsize=8)
        if np.isfinite(np.concatenate([l.get_ydata() for l in ax2.lines])).any():
            ax2.set_yscale("log")
        ax2.set_ylabel("n (dotted): positives" if what == "auc" else "n (dotted): scored queries", fontsize=7)
        ax2.tick_params(labelsize=7)
        ax.set_title(title, fontsize=9, color=INK2)
        ax.set_ylim(max(0.0, min(0.5, low) - 0.03), 1.02)
        if missing:
            ax.text(0.02, 0.03, f"no {', '.join(missing)} line: no lag has " + (f">= {MIN_CELL} positives and negatives" if what == "auc"
                                                                  else f">= {MIN_SCORED} scored queries"), transform=ax.transAxes,
                    fontsize=6.5, color=INK2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, frameon=False, loc="lower left" if not missing else "center left")
        _style(ax)

    typed = "by_type" in res
    for what, name, title in (("auc", "auc_vs_lag.png", "Pair AUC vs lag"), ("top1", "top1_vs_lag.png", "Query top-1 vs lag")):
        fig, axes = plt.subplots(1, 3 if typed else 1, figsize=(15 if typed else 6.4, 3.6), squeeze=False)
        for ax, g in zip(axes[0], (*EVENT_TYPES, "both") if typed else (None,)):
            curves(ax, tot if g in (None, "both") else res["by_type"][g]["total"]["scopes"], what,
                   title if g is None else f"{title}: {g}")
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

ROW_HEAD = ["video", "set", "problem_id", "type", "T", "lag", "hypo_id", "identity", "query_crop_uid"] + [
    f"{c}_{sc}" for sc in SCOPES for c in ("n_gallery", "has_positive", "top1", "rank_best_pos", "d_best_pos", "cos_best_pos", "cos_best_neg")]


def run(dataset: Path, templates: Path, out: Path, max_lag: int = 60, t_step: int = 1, d_bins: Sequence[float] = (1, 2, 5, 10, 20),
        gate_m: float = 3.0, gate_speed: float = 40.0, make_plots: bool = True, problems_only: bool = False,
        queries: str = "involved", sheets: bool = True, sheet_queries: int = 6, max_sheets: Optional[int] = None,
        videos_dir: Optional[Path] = None, annotation_dir: Optional[Path] = None) -> dict:
    """problems_only: T = the frames of the swap / switch problems (t_step ignored), see the module docstring and FULL_EVAL.md 4b.
    sheets (problems-only mode): one query x gallery sheet per problem (lag_sheets.py, 4b.2); videos_dir + annotation_dir add the
    context panel (frame T with predicted and annotated boxes)."""
    dataset, templates, out = Path(dataset), Path(templates), Path(out)
    check_out_dir(out)
    if (out / "report.md").exists():
        raise SystemExit(f"{out / 'report.md'} exists; give a new --out (nothing is overwritten)")
    edges = sorted(float(x) for x in d_bins)
    if not edges or max_lag < 1 or t_step < 1 or queries not in ("involved", "all") or sheet_queries < 1:
        raise SystemExit("need at least one d-bin edge, --max-lag >= 1, --t-step >= 1, --queries involved|all and --sheet-queries >= 1")
    tpl_files = {f.stem: (s, f) for s in SETS for f in sorted((templates / s).glob("*.npz"))}
    if not tpl_files:
        raise SystemExit(f"no templates (validation/*.npz, test/*.npz) in {templates}")
    ids = sorted(p.parent.name for p in dataset.glob("videos/*/meta.json"))
    dbins = dbin_labels(edges)
    groups = ("swap", "switch", "both") if problems_only else ("both",)
    out.mkdir(parents=True, exist_ok=True)
    total = {g: Level(max_lag, len(dbins)) for g in groups}
    sets: Dict[str, Dict[str, Level]] = {}
    videos, skipped, no_problems, status = [], [v for v in ids if v not in tpl_files], [], []
    ev_probs: List[dict] = []
    make_sheets = problems_only and sheets
    sheet_info: Dict[str, dict] = {}
    n_sheets = n_dropped = 0
    vindex = video_index(Path(videos_dir).resolve()) if make_sheets and videos_dir else None
    model = json.loads((templates / "manifest.json").read_text(encoding="utf-8")).get("model_name", "?")
    rows_f = open(out / "per_problem_lag.csv", "w", encoding="utf-8", newline="") if problems_only else None
    rows_w = csv.DictWriter(rows_f, fieldnames=ROW_HEAD, restval="") if rows_f else None
    if rows_w:
        rows_w.writeheader()
    for vid in (v for v in ids if v in tpl_files):
        split_name, tfile = tpl_files[vid]
        probs = []
        if problems_only:
            probs = [p for p in json.loads((dataset / "videos" / vid / "meta.json").read_text(encoding="utf-8")).get("problems", [])
                     if p.get("frame") is not None and p.get("type") in EVENT_TYPES]
            if not probs:
                no_problems.append(vid)
                continue
            ev_probs += probs
        t0 = time.time()
        meta, crops, emb = load_video(dataset, vid, tfile, f"{split_name}/{vid}")
        fps_meta = (meta.get("crop_params") or {}).get("effective_fps")
        fps = float(fps_meta or DEFAULT_FPS)
        fps_source = "meta effective_fps" if fps_meta else f"default {DEFAULT_FPS:g} (effective_fps missing)"
        speed = own_speed(crops, fps)
        warn = speed["median_speed_mps"] is not None and speed["median_speed_mps"] > gate_speed
        extra = {}
        if problems_only:
            lv, rows, st = scan_problems(crops, emb, probs, fps, max_lag, edges, gate_m, gate_speed, queries)
            for r in rows:
                rows_w.writerow({"video": vid, "set": split_name, **r})
            status += [{"video_id": vid, "set": split_name, **x} for x in st]
            if make_sheets:
                try:
                    sh = lag_sheets.write_video_sheets(
                        out, vid, probs, crops, emb, rows, max_lag=max_lag, queries_mode=queries, model=model, n_queries=sheet_queries,
                        videos_dir=Path(videos_dir).resolve() if videos_dir else None,
                        annotation_dir=Path(annotation_dir).resolve() if annotation_dir else None, vindex=vindex,
                        budget=None if max_sheets is None else max_sheets - n_sheets)
                    n_sheets += sh["n"]
                    n_dropped += sh["dropped"]
                    sheet_info[vid] = {"n": sh["n"], "dropped": sh["dropped"], "note": sh["note"]}
                except SHEET_ERRORS as e:
                    sheet_info[vid] = {"n": 0, "dropped": 0, "note": "", "error": str(e)}
                    print(f"[temporal] WARNING {vid}: sheets not written: {e}", file=sys.stderr, flush=True)
            extra = {"n_problems": len(probs), "n_queries": sum(x["n_queries"] for x in st)}
        else:
            lv = {"both": scan_video(crops, emb, fps, max_lag, t_step, edges, gate_m, gate_speed)}
        lvl = lv["both"]
        secs = round(time.time() - t0, 2)
        n_pairs = int(lvl.hist[("all", "pos")].sum() + lvl.hist[("all", "neg")].sum())
        print(f"[temporal] {vid} ({split_name}): {lvl.n_crops} crops, "
              + (f"{extra['n_problems']} problems, {extra['n_queries']} queries, {lvl.n_frames} blocks, " if problems_only
                 else f"{lvl.n_frames} frames T, ") + f"{n_pairs} labelled pairs, {secs} s", file=sys.stderr, flush=True)
        if warn:
            print(f"[temporal] WARNING {vid}: median own-track speed {speed['median_speed_mps']:.1f} m/s > gate speed {gate_speed:g} m/s "
                  f"(fps {fps:g}, {fps_source}): the gate is tighter than the vehicles move; check the video fps", file=sys.stderr, flush=True)
        videos.append({"video_id": vid, "set": split_name, "seconds": secs, "fps": fps, "fps_source": fps_source, **speed,
                       "speed_warning": bool(warn), **extra, **summarise(lvl, cells=False),
                       **({"types": {g: summarise(lv[g], cells=False) for g in EVENT_TYPES}} if problems_only else {})})
        for g in groups:
            total[g].add(lv[g])
            sets.setdefault(split_name, {g2: Level(max_lag, len(dbins)) for g2 in groups})[g].add(lv[g])
        del meta, crops, emb
    if rows_f:
        rows_f.close()
    res = {"total": summarise(total["both"]), "sets": {k: summarise(v["both"]) for k, v in sorted(sets.items())}, "videos": videos,
           "videos_evaluated": [v["video_id"] for v in videos], "videos_skipped": skipped, "videos_no_problems": no_problems,
           "per_set_videos": {k: sum(v["set"] == k for v in videos) for k in sets}, "d_bins": dbins}
    res["sheets"] = {"enabled": make_sheets, "off_reason": "`--no-sheets`" if problems_only else "sheets exist only with `--problems-only`",
                     "dir": "sheets", "n": n_sheets, "dropped": n_dropped, "videos": sheet_info,
                     "n_problems": sum(x["n_problems"] for x in videos if "n_problems" in x),
                     "skip_text": f"no query crop at T-1..T-{max_lag} of an involved hypothesis, or no crop at T"}
    if problems_only:
        res["event_check_line"] = event_check.no_change_line(ev_probs)
        res["by_type"] = {g: {"total": summarise(total[g]), "sets": {k: summarise(v[g]) for k, v in sorted(sets.items())}}
                          for g in EVENT_TYPES}
        res["problem_status"] = status
    cfg = {"max_lag": max_lag, "t_step": None if problems_only else t_step, "d_bin_edges": edges, "dbins": dbins, "gate_m": gate_m,
           "gate_speed_mps": gate_speed, "plots": make_plots, "hist_bins": HIST_BINS, "scopes": list(SCOPES),
           "dataset": str(dataset.resolve()), "templates": str(templates.resolve()),
           "manifest_sha256": sha256_file(templates / "manifest.json"), "meta_sha256": meta_digest(dataset),
           "n_videos_evaluated": len(videos), "n_videos_skipped": len(skipped)}
    if problems_only:
        cfg.update(problems_only=True, queries=queries, n_videos_no_problems=len(no_problems), sheets=make_sheets,
                   sheet_queries=sheet_queries, max_sheets=max_sheets)
    write_report(out, res, cfg)
    write_csvs(out, res, dbins)
    if make_plots and videos:
        plots(out, {**res, "_hist": total["both"].hist}, dbins)
    (out / "metrics.json").write_text(json.dumps(clean(res), indent=2, default=float), encoding="utf-8")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return clean(res)


def headline(r: dict) -> str:
    """cross_track AUC and ungated top-1 at lag 1 and at the last lag; the gated top-1 only as a diagnostic. Problems-only
    results (by_type): the same for swap and switch."""
    if "by_type" in r:
        return "; ".join(f"{g} " + headline({"total": r["by_type"][g]["total"]}) for g in EVENT_TYPES)
    s = r["total"]["scopes"]["cross_track"]["per_lag"]
    a, b = s[0], s[-1]
    return (f"cross_track auc_lag1={f4(a['auc'])} top1_lag1={top_str(a['top']['none'])} "
            f"auc_lag{b['lag']}={f4(b['auc'])} top1_lag{b['lag']}={top_str(b['top']['none'])} "
            f"(gated top-1, diagnostic: lag1 {top_str(a['top']['dist'])}, lag{b['lag']} {top_str(b['top']['dist'])})")


def positive_int(x: str) -> int:
    v = int(x)
    if v < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="problem_extractor.temporal_eval")
    ap.add_argument("--dataset", required=True, type=Path, help="<out_dir>/track_set")
    ap.add_argument("--templates", required=True, type=Path, help="<work>/templates/<model>__<preproc>")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-lag", type=int, default=60)
    ap.add_argument("--t-step", type=int, default=1, help="use the frames T with T %% t_step == 0 (ignored with --problems-only)")
    ap.add_argument("--d-bins", type=float, nargs="+", default=[1, 2, 5, 10, 20], help="bin edges in metres")
    ap.add_argument("--gate-m", type=float, default=3.0, help="distance gate: base distance (m)")
    ap.add_argument("--gate-speed-mps", type=float, default=40.0, help="distance gate: allowed speed (m/s), times k / fps")
    ap.add_argument("--problems-only", action="store_true",
                    help="T = the frames of the swap and switch problems of each video only (--t-step is ignored); "
                         "videos without such a problem are skipped and listed")
    ap.add_argument("--queries", choices=["involved", "all"], default=None,
                    help="with --problems-only: involved (default) = the crops at T-k of the hypotheses in the problem's hypo_ids, "
                         "all = every crop at T-k")
    ap.add_argument("--no-sheets", action="store_true", help="with --problems-only: do not write the per-problem sheets")
    ap.add_argument("--sheet-queries", type=positive_int, default=None, help="sheets: queries (crops at T-k) per involved hypothesis (default 6, >= 1)")
    ap.add_argument("--max-sheets", type=positive_int, default=None, help="sheets: write at most this many in total")
    ap.add_argument("--videos-dir", type=Path, default=None, help="sheets: folder of the videos (context panel: frame T with the boxes)")
    ap.add_argument("--annotation-dir", type=Path, default=None, help="sheets: folder of <video>.xml (annotated boxes of frame T)")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    if a.queries and not a.problems_only:
        ap.error("--queries needs --problems-only")
    given = [n for n, v in (("--no-sheets", a.no_sheets), ("--sheet-queries", a.sheet_queries), ("--max-sheets", a.max_sheets),
                            ("--videos-dir", a.videos_dir), ("--annotation-dir", a.annotation_dir)) if v]
    if given and not a.problems_only:
        print(f"WARNING: {', '.join(given)} ignored without --problems-only", file=sys.stderr)
    if (a.videos_dir is None) != (a.annotation_dir is None) and a.problems_only and not a.no_sheets:
        print("WARNING: the context panel of the sheets needs both --videos-dir and --annotation-dir; the sheets get no panel", file=sys.stderr)
    r = run(a.dataset, a.templates, a.out, a.max_lag, a.t_step, a.d_bins, a.gate_m, a.gate_speed_mps, not a.no_plots,
            a.problems_only, a.queries or "involved", not a.no_sheets, a.sheet_queries or 6, a.max_sheets, a.videos_dir, a.annotation_dir)
    print(no_sheets_line(r["sheets"]) or f"sheets: {r['sheets']['n']} in {a.out / 'sheets'}")
    print(f"{headline(r)} out={a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
