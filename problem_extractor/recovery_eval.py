"""Recovery (post-event re-link) evaluation from kit templates (docs/FULL_EVAL.md sections 4c, 4d).

  python -m problem_extractor.recovery_eval --dataset <out_dir>/track_set --templates <work>/templates/<model>__<preproc> --out <dir>
      [--direction post_query|history_query|both]
      [--post-frames 10] [--post-offset 0] [--history-window 60] [--parts 3] [--per-part 2] [--post-queries involved|all]
      [--gate-m 3] [--gate-speed-mps 40] [--lambdas 0 0.25 0.5 1 2 4 8] [--dist-scale-px 100] [--no-distance-factor] [--no-correctability]
      [--videos-dir D --annotation-dir A] [--sheet-queries 6] [--no-sheets] [--max-sheets N]

--direction post_query (default): after a swap / switch at frame T the crops of the frames T+offset .. T+offset+post-1 (queries: the involved
hypotheses, or all) are matched against the history tracks of T-window..T-1, each represented by sampled crops (start / mid / end parts); the
re-ID decision (top-1 track) is compared with the tracker's own assignment (the query's own hypothesis): tracker accuracy, re-ID accuracy,
CORRECTED (tracker wrong or absent, re-ID right), HARMED (tracker right, re-ID wrong), plus a threshold sweep.
--direction history_query (the inverse): the history tracks of the involved hypotheses (their sampled crops) are the queries and the post-event
tracks of every hypothesis (all their crops in T+offset .. T+offset+post-1) the gallery; the tracker's assignment is the candidate with the same
hypothesis id. --direction both runs both into <out>/post_query/ and <out>/history_query/ with a comparison report.md in <out>.
Counters are additive per (set, video, type, offset, variant, gate), so every table is a sum over keys.

The top of every report and the stdout headline give the accuracy of the correction per problem (fully / partly / not corrected, harmed, no tracker
error, no candidate, upper bound, achieved rate; all videos and test videos, per type); `problem_outcomes.csv` and the report list every problem with
its reason and sheet. Keypoint overlap (shared / union visible keypoints) is a diagnostic section and per_query.csv columns, never part of a score.

Distance factor (section 4c.2): variants `dist` (smallest pixel distance to the anchor box of the track) and `fused<lambda>`
(cosine - lambda * d_px / scale), lambda chosen on the validation videos. Correctability statistics and plots: correctability.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from array import array
from collections import Counter
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from .event_eval import DEFAULT_FPS, EVENT_TYPES, KP_BINS, SHEET_ERRORS, Crop, clean, kp_bin, load_video, no_sheets_line, query_identity, table
from . import correctability, event_check, recovery_sheets
from .inputs import video_index
from .lag_sheets import pick_queries
from .pipeline import check_out_dir
from .reid_problem import meta_digest, pct
from .temporal_eval import own_speed
from reid_eval.common import sha256_file  # noqa: E402
from reid_eval.metrics import exact_auc  # noqa: E402
from reid_eval.templates import SETS  # noqa: E402

DIRECTIONS = ("post_query", "history_query")            # post_query: post-event crops are the queries; history_query: the history tracks are
VARIANTS = ("mean", "max", "start", "mid", "end")      # cosine variants
HEAD = "mean"
GATES = ("none", "gated")                                # gated = the road-distance gate (metres); not the pixel-distance variants
DEFAULT_LAMBDAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
DIST_SCALE_PX = 100.0
STATUSES = ("own_correct", "own_wrong", "own_absent")
KEYS = ("set", "video", "type", "offset", "variant", "gate", "subset")
SUBSETS = ("all", "clean")
MIXED_PURITY = 0.6           # a gallery track whose window purity is below this is `mixed`
NK = 12                      # counters: queries, scored, top1, top3, rank sum, n ranked, 6 cells (status x top-1 correct / wrong)
THRESHOLDS = (None,) + tuple(round(0.05 * i, 2) for i in range(21))
REPORT_THRESHOLDS = (None, 0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def fused_name(lam: float) -> str:
    return f"fused{lam:g}"


def distance_variants(lambdas: Optional[Sequence[float]]) -> Tuple[str, ...]:
    return () if lambdas is None else ("dist",) + tuple(fused_name(l) for l in lambdas)


def box_centre(b: Sequence[float]) -> Tuple[float, float]:
    return b[0] + b[2] / 2, b[1] + b[3] / 2


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-12)


# ---------------------------------------------------------------- gallery

@dataclass
class Track:
    hypo: int
    crops: List[Crop]                 # all crops in the history window, by frame
    parts: List[List[Crop]]           # sampled crops per part (the representation used for the scores)
    identity: Optional[str]           # majority GT over ALL window crops (ties: the smaller id)
    purity: float                     # share of the labelled window crops with that identity
    sampled_purity: float             # same over the sampled crops only (diagnostic)
    tied: Tuple[str, ...]             # identities tied for the majority (more than one: the track is mixed)
    ids: frozenset                    # every GT that appears on a window crop
    mixed: bool                       # purity < MIXED_PURITY
    last: Crop                        # the last crop of the window
    part_sizes: List[int]             # window crops per part (the groups the sampled crops are taken from)

    @property
    def n_per_part(self) -> List[int]:
        return [len(p) for p in self.parts]

    @property
    def first_frame(self) -> int:
        return self.crops[0].frame

    @property
    def last_frame(self) -> int:
        return self.last.frame

    @property
    def first(self) -> Crop:
        return self.crops[0]

    @property
    def window_parts(self) -> str:
        return ";".join(map(str, self.part_sizes))

    @property
    def sampled_frames(self) -> str:
        """`s:713;721|m:725;730|e:740;750` (letters as on the sheets)."""
        return "|".join(f"{recovery_sheets.part_letters(len(self.parts), i)}:" + ";".join(str(c.frame) for c in p) for i, p in enumerate(self.parts))


def label_share(crops: Sequence[Crop], ident: Optional[str]) -> float:
    lab = [c.identity for c in crops if c.identity is not None]
    return sum(i == ident for i in lab) / len(lab) if lab and ident is not None else 0.0


def split_groups(crops: Sequence[Crop], n_parts: int) -> List[List[Crop]]:
    """Window crops by frame -> `n_parts` contiguous groups of (nearly) equal count; fewer crops than n_parts: one group per crop."""
    cs = sorted(crops, key=lambda c: (c.frame, c.crop_uid))
    n = len(cs)
    return [[cs[i]] for i in range(n)] if n < n_parts else [[cs[i] for i in idx] for idx in np.array_split(np.arange(n), n_parts)]


def sample_parts(crops: Sequence[Crop], n_parts: int, per_part: int) -> List[List[Crop]]:
    """The groups of `split_groups`, `per_part` evenly spaced crops from each (one crop: the middle one); fewer crops than
    n_parts * per_part: all crops (same groups)."""
    groups = split_groups(crops, n_parts)
    n = sum(map(len, groups))
    if n < n_parts * per_part:
        return groups
    out = []
    for g in groups:
        pick = [len(g) // 2] if per_part == 1 else np.linspace(0, len(g) - 1, per_part).round().astype(int)
        out.append([g[i] for i in pick])
    return out


def tracks_in(by_frame: Dict[int, List[Crop]], frames: range, n_parts: int, per_part: int) -> List[Track]:
    """One track per hypothesis with a crop in `frames` (by_frame: frame -> crops sorted by crop_uid, built once per video), ordered by hypothesis id."""
    win: Dict[int, List[Crop]] = {}
    for f in frames:
        for c in by_frame.get(f, ()):
            win.setdefault(c.hypo, []).append(c)
    tracks = []
    for h in sorted(win):
        cs = win[h]
        parts = sample_parts(cs, n_parts, per_part)
        votes = Counter(c.identity for c in cs if c.identity is not None)
        ident = query_identity(cs)
        top = max(votes.values()) if votes else 0
        purity = label_share(cs, ident)
        tracks.append(Track(h, cs, parts, ident, purity, label_share([c for p in parts for c in p], ident),
                            tuple(sorted((i for i, n in votes.items() if n == top), key=lambda i: (0, int(i), i) if i.isdigit() else (1, 0, i))),
                            frozenset(votes), ident is not None and purity < MIXED_PURITY, cs[-1], [len(g) for g in split_groups(cs, n_parts)]))
    return tracks


def build_tracks(by_frame: Dict[int, List[Crop]], T: int, window: int, n_parts: int, per_part: int) -> List[Track]:
    """The history tracks of a problem: every hypothesis with a crop in T-window..T-1."""
    return tracks_in(by_frame, range(T - window, T), n_parts, per_part)


def part_index(variant: str, n_parts: int) -> int:
    return {"start": 0, "mid": n_parts // 2, "end": n_parts - 1}[variant]


_popcount = int.bit_count if hasattr(int, "bit_count") else lambda x: bin(x).count("1")


def kp_overlap(qcrops: Sequence[Crop], gcrops: Sequence[Crop]) -> Optional[Tuple[float, float, float]]:
    """Keypoint overlap of two crop sets. Per (query crop, gallery crop) pair with keypoint information on both: shared = |visible_q & visible_g|,
    union = |visible_q | visible_g|. Returns (mean shared, mean union, kp_rate = total shared / total union, 0 when the union is empty); one
    crop against one crop is exactly shared / union. None when no pair has keypoints on both crops (crops without keypoints are excluded)."""
    s = u = n = 0
    for a in qcrops:
        for b in gcrops:
            if a.vis is not None and b.vis is not None:
                s += _popcount(a.vis & b.vis)
                u += _popcount(a.vis | b.vis)
                n += 1
    return (s / n, u / n, s / u if u else 0.0) if n else None


def mean_visible(crops: Sequence[Crop]) -> Optional[float]:
    v = [c.n_visible for c in crops if c.n_visible is not None]
    return float(np.mean(v)) if v else None


class Gallery:
    """The candidate tracks of one problem with their score matrices (unit vectors). post_query: the history tracks, anchored at their LAST window
    crop (box, position, frame); history_query: the post-event tracks, anchored at their FIRST crop; `name` says what the tracks are."""

    def __init__(self, tracks: List[Track], U: Dict[str, np.ndarray], anchor: str = "last", name: str = "history"):
        self.tracks, self.name = tracks, name
        self.index = {t.hypo: i for i, t in enumerate(tracks)}
        self.units = [np.stack([U[c.crop_uid] for p in t.parts for c in p]) for t in tracks]
        self.crops = [[c for p in t.parts for c in p] for t in tracks]                 # the crops the scores are made of
        self.anchors = [t.last if anchor == "last" else t.first for t in tracks]
        self.centres = np.array([box_centre(a.bbox) for a in self.anchors], float).reshape(-1, 2)
        self.anchor_frames = np.array([a.frame for a in self.anchors], int)
        self.mean = np.stack([unit(u.mean(0)) for u in self.units]) if tracks else np.zeros((0, 1), np.float32)
        self.U = U

    @cached_property
    def pv(self) -> Dict[str, np.ndarray]:                           # per-part mean units: only the post_query scores use them
        return {v: np.stack([unit(np.mean([self.U[c.crop_uid] for c in t.parts[part_index(v, len(t.parts))]], 0)) for t in self.tracks])
                if self.tracks else np.zeros((0, 1), np.float32) for v in ("start", "mid", "end")}

    def scores(self, qu: np.ndarray) -> Dict[str, np.ndarray]:
        out = {"mean": self.mean @ qu, "max": np.array([float((u @ qu).max()) for u in self.units], np.float32)}
        out.update({v: m @ qu for v, m in self.pv.items()})
        return out

    def scores_track(self, qparts: Sequence[np.ndarray]) -> Dict[str, np.ndarray]:
        """The query is a track (history_query): `qparts` = the unit vectors of its sampled crops per part. Track-level score = the mean cosine over
        (query crops x candidate crops): `mean` all query crops, `max` the best pair, `start` / `mid` / `end` only that part of the query."""
        allq = np.concatenate(qparts)
        gm = np.stack([u.mean(0) for u in self.units])
        out = {"mean": gm @ allq.mean(0), "max": np.array([float((u @ allq.T).max()) for u in self.units], np.float32)}
        out.update({v: gm @ qparts[part_index(v, len(qparts))].mean(0) for v in ("start", "mid", "end")})
        return out

    def keypoints(self, qcrops: Sequence[Crop]) -> dict:
        """Per candidate track: mean shared / union visible keypoints and kp_rate against the query crops (nan = no keypoint information), mean n_visible."""
        ov = [kp_overlap(qcrops, g) for g in self.crops]
        nv = [mean_visible(g) for g in self.crops]
        col = lambda k: np.array([np.nan if o is None else o[k] for o in ov], float)
        return {"shared": col(0), "union": col(1), "rate": col(2), "n_vis_g": np.array([np.nan if x is None else x for x in nv], float),
                "n_vis_q": mean_visible(qcrops)}


def evaluate(gal: Gallery, qu, gt: Optional[str], hypo: int, frame: int, pos, fps: float, gate_m: float,
             gate_speed: float, bbox=None, lambdas: Optional[Sequence[float]] = None, scale: float = DIST_SCALE_PX,
             qcrops: Optional[Sequence[Crop]] = None) -> dict:
    """Scores, correctness, tracker status and, per (variant, gate), the top-1 track, its correctness and the rank of the first
    correct track. Ranking: descending score, ties to the lowest hypothesis id (the gallery order); the gate removes candidates.
    `qu` = the unit vector of a query crop, or (history_query) the list of unit-vector matrices per part of a query track.
    With `bbox` (the query box x, y, w, h) the pixel distance d_px to the anchor box of every track and the frame gap are computed; with
    `lambdas` too the variants `dist` (score = -d_px) and `fused<lambda>` (cosine - lambda * d_px / scale) are added. With `qcrops` (the crops
    the query is made of) the keypoint overlap with every track is added as res["kp"] (diagnostic only, never part of a score)."""
    tracks = gal.tracks
    nt = len(tracks)
    sc = gal.scores(qu) if isinstance(qu, np.ndarray) else gal.scores_track(qu)
    correct = np.array([gt is not None and t.identity is not None and t.identity == gt for t in tracks], bool)
    own = gal.index.get(hypo)
    status = "own_absent" if own is None else "own_correct" if correct[own] else "own_wrong"
    d_px = gap = None
    if bbox is not None:
        qc = box_centre(bbox)
        d_px = np.hypot(gal.centres[:, 0] - qc[0], gal.centres[:, 1] - qc[1])
        gap = np.abs(frame - gal.anchor_frames)
        if lambdas is not None:
            sc["dist"] = -d_px
            sc.update({fused_name(l): sc[HEAD] - l * d_px / scale for l in lambdas})
    allowed = {"none": np.ones(nt, bool), "gated": np.ones(nt, bool)}
    if pos is not None:
        for i, a in enumerate(gal.anchors):
            if a.position is not None:
                d = float(np.hypot(pos[0] - a.position[0], pos[1] - a.position[1]))
                allowed["gated"][i] = d <= gate_m + gate_speed * abs(frame - a.frame) / fps
    scored = bool(gt is not None and correct.any())
    reason = None if scored else "gt missing" if gt is None else f"identity not in {gal.name}" if not any(gt in t.ids for t in tracks) \
        else "identity only a minority in a track"
    res = {"scores": sc, "correct": correct, "own": own, "status": status, "scored": scored, "reason": reason, "d_px": d_px, "gap": gap,
           "variants": list(sc),
           "clean": not (gt is not None and any(t.mixed and gt in t.tied for t in tracks))}   # clean: no mixed track has this GT among its majority
    if qcrops is not None:
        res["kp"] = gal.keypoints(qcrops)
    for v in sc:
        for g in GATES:
            cand = np.nonzero(allowed[g])[0]
            order = cand[np.lexsort((cand, -sc[v][cand]))]
            hits = np.nonzero(correct[order])[0]
            top = int(order[0]) if len(order) else None
            res[(v, g)] = {"top": top, "top1_correct": bool(top is not None and correct[top]),
                           "rank": int(hits[0]) + 1 if len(hits) else None, "order": order}
    return res


def verdict(res: dict, variant: str = HEAD, gate: str = "none") -> str:
    if not res["scored"]:
        return "-"
    ok = res[(variant, gate)]["top1_correct"]
    return "CORRECTED" if res["status"] != "own_correct" and ok else "HARMED" if res["status"] == "own_correct" and not ok else "same"


# ---------------------------------------------------------------- counters and metrics

def add_counts(agg: dict, prefix: tuple, res: dict, subset: str = "all") -> None:
    for v in res["variants"]:
        for g in GATES:
            vec = agg.setdefault((*prefix, v, g, subset), np.zeros(NK, np.int64))
            vec[0] += 1
            if res["scored"]:
                r = res[(v, g)]
                vec[1] += 1
                vec[2] += r["top1_correct"]
                vec[3] += r["rank"] is not None and r["rank"] <= 3
                if r["rank"] is not None:
                    vec[4] += r["rank"]
                    vec[5] += 1
                vec[6 + 2 * STATUSES.index(res["status"]) + (0 if r["top1_correct"] else 1)] += 1


def agg_sum(agg: dict, **where) -> np.ndarray:
    where.setdefault("subset", "all")                    # the `clean` counters are a subset of the `all` ones: never added up
    tot = np.zeros(NK, np.int64)
    for k, vec in agg.items():
        if all(w is None or k[KEYS.index(n)] == w for n, w in where.items()):
            tot += vec
    return tot


def ratio(a, b) -> Optional[float]:
    return float(a / b) if b else None


def metrics_of(vec: np.ndarray) -> dict:
    n_s, c = int(vec[1]), vec[6:12]
    own_c, own_w, own_a = int(c[0] + c[1]), int(c[2] + c[3]), int(c[4] + c[5])
    corrected, harmed = int(c[2] + c[4]), int(c[1])
    return {"n_queries": int(vec[0]), "n_scored": n_s, "top1": ratio(vec[2], n_s), "top3": ratio(vec[3], n_s),
            "mean_rank": ratio(vec[4], vec[5]), "n_ranked": int(vec[5]), "tracker_acc": ratio(own_c, n_s),
            "tracker_acc_linked": ratio(own_c, own_c + own_w), "both_right": int(c[0]), "both_wrong": int(c[3] + c[5]), "own_correct": own_c,
            "own_wrong": own_w, "own_absent": own_a, "corrected": corrected, "harmed": harmed, "net": corrected - harmed,
            "fix_share": ratio(corrected, own_w + own_a), "break_share": ratio(harmed, own_c),
            "table": {s: {"top1_correct": int(c[2 * i]), "top1_wrong": int(c[2 * i + 1])} for i, s in enumerate(STATUSES)}}


def sweep(items: List[tuple], thresholds=THRESHOLDS, new_scores: Sequence[float] = ()) -> List[dict]:
    """items = (top-1 score, own score or -inf, top-1 is the own track, top-1 correct, status index) of the scored crop queries.
    new_scores = the top-1 scores of the NOT scored queries that are a new vehicle (GT given, no correct gallery track, own_absent): re-ID
    would link each of them to a wrong history track when its score >= t (`false_link`); net_with_false_links = corrected - harmed - false_link."""
    a = np.array(items, float).reshape(-1, 5)
    nv = np.asarray(new_scores, float)
    s1, so, top_own, ok, st = a[:, 0], a[:, 1], a[:, 2] > 0, a[:, 3] > 0, a[:, 4].astype(int)
    tracker_ok = st == 0
    out = []
    for t in thresholds:
        override = ~top_own & (so < s1) & (s1 >= (-np.inf if t is None else t))
        final = np.where(override, ok, tracker_ok)
        corrected, harmed = int((~tracker_ok & final).sum()), int((tracker_ok & ~final).sum())
        false_link = int((nv >= (-np.inf if t is None else t)).sum())
        out.append({"threshold": t, "n_scored": len(a), "n_new_vehicle": len(nv), "overridden": int(override.sum()), "corrected": corrected,
                    "harmed": harmed, "false_link": false_link, "net": corrected - harmed, "net_with_false_links": corrected - harmed - false_link,
                    "accuracy": ratio(final.sum(), len(a))})
    return out


# ---------------------------------------------------------------- csv rows

PER_VARIANT = ("top1_correct", "rank", "score_top1", "score_best_correct", "top1_hypo", "d_px_top1")
TRACK_KEYS = ("first_frame", "last_frame", "window_parts", "sampled_frames")
# keypoint columns (diagnostic): n_vis = mean visible keypoints of the crops a side is made of (the sampled crops), kp_rate = shared / union
# visible keypoints against the top-1, the correct (best cosine) and the own track (docs/FULL_EVAL.md 4d.2)
KP_KEYS = ["n_vis_q", "n_vis_g_top1", "n_vis_g_correct", "kp_rate_top1", "kp_rate_correct", "kp_rate_own"]
QUERY_TRACK_KEYS = ["query_purity", "query_mixed", "query_first_frame", "query_sampled_frames"]    # history_query only: the query track
LOCATE_KEYS = (["n_correct", "correct_hypos", "correct_hypo", "d_px_correct", "gap_correct", "d_px_top1", "gap_top1"]
               + [f"{w}_{k}" for w in ("top1", "correct") for k in TRACK_KEYS])
ROW_FIXED = ["video", "set", "problem_id", "type", "T", "hypo", "frame", "offset", "query_crop_uid", "query_gt", "scored", "no_candidate_reason",
             "own_status", "own_rank", "own_score", "top1_hypo", "top1_identity", "top1_purity", "top1_sampled_purity", "top1_mixed", "top1_score",
             "top1_correct", "rank_first_correct", "top1_correct_gated", "rank_first_correct_gated", "verdict", "clean",
             "box_h", "box_area", "distance_m", "occluded", "n_visible", "n_gallery", "correct_purity", "correct_mixed",
             "cos_best_correct", "cos_best_wrong", "cos_margin", "gap_own", "d_px_own"] + KP_KEYS + QUERY_TRACK_KEYS + LOCATE_KEYS + [
             f"own_{k}" for k in TRACK_KEYS]
GALLERY_HEAD = ["video", "set", "problem_id", "type", "T", "hypo", "involved", "n_window_crops", "identity", "purity", "sampled_purity", "mixed",
                "tied_identities", "crops_per_part", "last_crop_uid", "anchor_crop_uid", "n_vis_mean", "n_vis_parts", *TRACK_KEYS]
PROBLEM_FIXED = ["video", "set", "problem_id", "type", "T", "hypo", "n_post_crops", "n_query_crops", "gt", "scored", "no_candidate_reason", "own_status", "own_rank", "own_score",
                 "top1_hypo", "top1_identity", "top1_correct", "rank_first_correct", "verdict", "n_gallery_tracks"] + LOCATE_KEYS


def row_head(variants: Sequence[str]) -> List[str]:
    return ROW_FIXED + [f"{c}_{v}" for v in variants for c in PER_VARIANT]


def problem_head(variants: Sequence[str]) -> List[str]:
    return PROBLEM_FIXED + [f"{c}_{v}" for v in variants for c in ("top1_correct", "rank")]


def fl(x) -> Optional[float]:
    return None if x is None else float(x)


def at(a, i) -> Optional[float]:
    return None if a is None or i is None or np.isnan(a[i]) else float(a[i])


def track_cols(t: Optional[Track], prefix: str) -> dict:
    return {(f"{prefix}_{k}" if prefix else k): None if t is None else getattr(t, k) for k in TRACK_KEYS}


def locate(res: dict, tracks: List[Track]) -> dict:
    """Where the headline top-1 track and the correct track (the correct one with the best cosine; `correct_hypos` lists all) are: pixel distance
    and frame gap to the query, and the history of each track (first / last frame, window crops per part, sampled frames)."""
    top, sc, corr = res[(HEAD, "none")]["top"], res["scores"][HEAD], res["correct"]
    bc = int(np.argmax(np.where(corr, sc, -np.inf))) if corr.any() else None
    return {"n_correct": int(corr.sum()), "correct_hypos": ";".join(str(t.hypo) for t, c in zip(tracks, corr) if c) or None,
            "correct_hypo": None if bc is None else tracks[bc].hypo, "d_px_correct": at(res["d_px"], bc), "gap_correct": at(res["gap"], bc),
            "d_px_top1": at(res["d_px"], top), "gap_top1": at(res["gap"], top),
            **track_cols(None if top is None else tracks[top], "top1"), **track_cols(None if bc is None else tracks[bc], "correct")}


def kp_cols(res: dict, top: Optional[int], bc: Optional[int], own: Optional[int]) -> dict:
    """Keypoint columns of a query row (empty when the keypoints were not computed)."""
    kp = res.get("kp")
    if kp is None:
        return {}
    return {"n_vis_q": kp["n_vis_q"], "n_vis_g_top1": at(kp["n_vis_g"], top), "n_vis_g_correct": at(kp["n_vis_g"], bc),
            "kp_rate_top1": at(kp["rate"], top), "kp_rate_correct": at(kp["rate"], bc), "kp_rate_own": at(kp["rate"], own)}


def query_row(res: dict, tracks: List[Track], q: Crop, qtrack: Optional[Track] = None) -> dict:
    """The per_query.csv columns of a query (without video / problem keys): a crop (post_query) or the last crop of a history track `qtrack`
    (history_query; `q` then carries the track's identity and its mean n_visible)."""
    h = res[(HEAD, "none")]
    own, scored, sc = res["own"], res["scored"], res["scores"][HEAD]
    top = tracks[h["top"]] if h["top"] is not None else None
    corr = res["correct"]
    bc = int(np.argmax(np.where(corr, sc, -np.inf))) if corr.any() else None
    wrong = int(np.argmax(np.where(~corr, sc, -np.inf))) if (~corr).any() else None
    g = res[(HEAD, "gated")]
    pos_own = None if own is None else int(np.nonzero(h["order"] == own)[0][0]) + 1
    row = {"query_crop_uid": q.crop_uid, "query_gt": q.identity, "scored": int(scored), "no_candidate_reason": res["reason"],
           "own_status": res["status"], "own_rank": pos_own, "own_score": at(sc, own), "top1_hypo": None if top is None else top.hypo,
           "top1_identity": None if top is None else top.identity, "top1_purity": None if top is None else round(top.purity, 4),
           "top1_sampled_purity": None if top is None else round(top.sampled_purity, 4), "top1_mixed": None if top is None else int(top.mixed),
           "top1_score": at(sc, h["top"]), "top1_correct": int(h["top1_correct"]) if scored else None, "rank_first_correct": h["rank"],
           "top1_correct_gated": int(g["top1_correct"]) if scored else None, "rank_first_correct_gated": g["rank"],
           "verdict": verdict(res), "clean": int(res["clean"]),
           "box_h": q.bbox[3], "box_area": q.bbox[2] * q.bbox[3], "distance_m": q.distance, "occluded": None if q.occluded is None else int(q.occluded),
           "n_visible": q.n_visible, "n_gallery": len(tracks), "correct_purity": None if bc is None else round(tracks[bc].purity, 4),
           "correct_mixed": None if bc is None else int(tracks[bc].mixed), "cos_best_correct": at(sc, bc), "cos_best_wrong": at(sc, wrong),
           "cos_margin": None if bc is None or wrong is None else float(sc[bc] - sc[wrong]), "gap_own": at(res["gap"], own),
           "d_px_own": at(res["d_px"], own), **kp_cols(res, h["top"], bc, own), **locate(res, tracks),
           **track_cols(None if own is None else tracks[own], "own")}
    if qtrack is not None:
        row.update({"query_purity": round(qtrack.purity, 4), "query_mixed": int(qtrack.mixed), "query_first_frame": qtrack.first_frame,
                    "query_sampled_frames": qtrack.sampled_frames})
    for v in res["variants"]:
        r, sv = res[(v, "none")], res["scores"][v]
        row.update({f"top1_correct_{v}": int(r["top1_correct"]) if scored else None, f"rank_{v}": r["rank"],
                    f"score_top1_{v}": at(sv, r["top"]), f"score_best_correct_{v}": fl(sv[corr].max()) if corr.any() else None,
                    f"top1_hypo_{v}": None if r["top"] is None else tracks[r["top"]].hypo, f"d_px_top1_{v}": at(res["d_px"], r["top"])})
    return row


# ---------------------------------------------------------------- report

def f4(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def rate(x: Optional[float], n: int) -> str:
    return f"{pct(x)} (n={n})"


def headline_rows(agg: dict, variant: str, gate: str, subset: str = "all", **where) -> List[list]:
    rows = []
    for ty in (*EVENT_TYPES, "both"):
        m = metrics_of(agg_sum(agg, type=None if ty == "both" else ty, variant=variant, gate=gate, subset=subset, **where))
        rows.append([ty, m["n_queries"], m["n_scored"], m["own_correct"], m["own_wrong"], m["own_absent"],
                     rate(m["tracker_acc_linked"], m["own_correct"] + m["own_wrong"]), rate(m["tracker_acc"], m["n_scored"]),
                     rate(m["top1"], m["n_scored"]), pct(m["top3"]), f4(m["mean_rank"]), m["corrected"], m["harmed"], f"{m['net']:+d}",
                     rate(m["fix_share"], m["own_wrong"] + m["own_absent"]), rate(m["break_share"], m["own_correct"])])
    return rows


HEAD_COLS = ["type", "queries", "scored", "own correct", "own wrong (wrong link)", "own absent (no link)", "tracker accuracy, linked tracks",
             "tracker accuracy, overall", "re-ID top-1", "re-ID top-3", "mean rank 1st correct", "corrected", "harmed", "net",
             "tracker errors fixed", "correct assignments broken"]


def match_rows(agg: dict, lam: float, **where) -> List[list]:
    rows = []
    for label, v, g in (("reid (cosine, mean)", HEAD, "none"), ("dist (pixel distance only)", "dist", "none"),
                        (f"fused (lambda*={lam:g})", fused_name(lam), "none"), ("reid + road-distance gate", HEAD, "gated")):
        m = metrics_of(agg_sum(agg, variant=v, gate=g, **where))
        rows.append([label, m["n_scored"], rate(m["top1"], m["n_scored"]), m["corrected"], m["harmed"], f"{m['net']:+d}"])
    return rows


def qkind(cfg: dict) -> str:
    return "track" if cfg["direction"] == "history_query" else "crop"


def distance_lines(res: dict, cfg: dict) -> List[str]:
    """Report sections of the distance factor (docs/FULL_EVAL.md 4c.2): matching variants, lambda sweep, per type / offset / video, fused threshold."""
    agg, lc = res["_agg"], res["lambda_choice"]
    lam = lc["lambda"]
    fv = fused_name(lam)
    cols = ["matching", "scored", "top-1", "corrected", "harmed", "net"]
    L = ["## Distance factor: matching variants", "",
         ("- `d_px` = Euclidean distance in image pixels between the centre of the box of the query's last history crop and the centre of the box of the "
          "candidate's FIRST post-event crop; `gap` = frames between the two. " if cfg["direction"] == "history_query" else
          "- `d_px` = Euclidean distance in image pixels between the centre of the query box and the centre of the box of the track's LAST crop in the "
          "history window; `gap` = query frame - that crop's frame. ") +
         f"`dist` ranks by the smallest `d_px` only (what a tracker does). "
         f"`fused(lambda)` score = cosine - lambda * d_px / {cfg['dist_scale_px']:g} px (lambda = 1: {cfg['dist_scale_px']:g} px cost 1.0 of cosine), larger is better. "
         "lambda = 0 is the cosine variant `mean` (a check: the same numbers).",
         f"- lambda sweep {', '.join(f'{l:g}' for l in cfg['lambdas'])}; lambda* = the lambda with the best net (corrected - harmed, ties to the smaller lambda) on the "
         f"**{lc['basis']}** videos: **lambda* = {lam:g}**." + (" No validation query was scored: chosen on all queries, so every number below is in-sample." if lc["in_sample"] else
                                                               " The test numbers use it; the all-videos numbers include the validation videos the lambda was chosen on (in-sample)."),
         "- `reid + road-distance gate` = the cosine variant with the metre gate of 4c (diagnostic).", ""]
    for name, where in (("validation (lambda chosen here)", {"set": "validation"}), ("test (held out)", {"set": "test"}),
                        ("all videos (in-sample for lambda*)", {})):
        L += [f"### {name}, both types", ""] + table(cols, match_rows(agg, lam, **where)) + [""]
    for ty in EVENT_TYPES:
        L += [f"### all videos, {ty} (in-sample for lambda*)", ""] + table(cols, match_rows(agg, lam, type=ty)) + [""]
    rows = []
    for l in cfg["lambdas"]:
        m = {k: metrics_of(agg_sum(agg, variant=fused_name(l), gate="none", **w)) for k, w in
             (("val", {"set": "validation"}), ("test", {"set": "test"}), ("all", {}), ("swap", {"type": "swap"}), ("switch", {"type": "switch"}))}
        rows.append([f"{l:g}" + (" (= cosine)" if l == 0 else "") + (" *" if l == lam else ""), m["val"]["n_scored"], rate(m["val"]["top1"], m["val"]["n_scored"]),
                     f"{m['val']['net']:+d}", m["test"]["n_scored"], rate(m["test"]["top1"], m["test"]["n_scored"]), f"{m['test']['net']:+d}",
                     rate(m["all"]["top1"], m["all"]["n_scored"]), m["all"]["corrected"], m["all"]["harmed"], f"{m['all']['net']:+d}",
                     f"{m['swap']['net']:+d}", f"{m['switch']['net']:+d}"])
    L += ["## Lambda sweep (fused, no gate)", "", "`*` = lambda*. Plot: `plots/lambda_sweep.png`.", ""]
    L += table(["lambda", "val scored", "val top-1", "val net", "test scored", "test top-1", "test net", "all top-1", "all corrected", "all harmed",
                "all net", "swap net (all)", "switch net (all)"], rows) + [""]
    if cfg["direction"] == "post_query":
        L += [f"## Per frame offset: reid / dist / fused (lambda*={lam:g}), both types, no gate, all videos (in-sample for lambda*)", ""]
        rows = []
        for k in range(cfg["post_frames"]):
            ms = [metrics_of(agg_sum(agg, offset=k, variant=v, gate="none")) for v in (HEAD, "dist", fv)]
            rows.append([f"+{k}", ms[0]["n_scored"]] + [pct(m["top1"]) for m in ms] + [f"{m['net']:+d}" for m in ms])
        L += table(["offset", "scored", "top-1 reid", "top-1 dist", "top-1 fused", "net reid", "net dist", "net fused"], rows) + [""]
    L += [f"## Per video: reid / dist / fused (lambda*={lam:g}), both types, no gate (validation videos are in-sample for lambda*)", ""]
    rows = []
    for v in res["videos"]:
        ms = [metrics_of(agg_sum(agg, video=v["video_id"], variant=x, gate="none")) for x in (HEAD, "dist", fv)]
        rows.append([v["video_id"], v["set"], ms[0]["n_scored"]] + [pct(m["top1"]) for m in ms] + [f"{m['net']:+d}" for m in ms])
    L += table(["video", "set", "scored", "top-1 reid", "top-1 dist", "top-1 fused", "net reid", "net dist", "net fused"], rows) + [""]
    L += [f"## Threshold for fused (lambda*={lam:g}): override the tracker only if the fused score >= t (no gate, {qkind(cfg)} queries; all videos, in-sample for lambda*)", "",
          "Same rule and columns as the cosine threshold table, with the fused score (cosine - lambda* d_px / scale, so it can be negative); the thresholds are 20 "
          "equal steps between the lowest and the highest top-1 fused score of the scored queries. Full sweep: `threshold_fused.csv` (column `basis`). "
          "All numbers here include the validation videos lambda* was chosen on.", ""]
    for ty in (*EVENT_TYPES, "both"):
        rs = res["threshold_fused"][ty]
        rows = [[("none" if r["threshold"] is None else f"{r['threshold']:.3f}"), r["overridden"], r["corrected"], r["harmed"], r["false_link"],
                 f"{r['net']:+d}", f"{r['net_with_false_links']:+d}", pct(r["accuracy"])] for r in rs[::2]]
        L += [f"### {ty} (n scored {rs[0]['n_scored']}, new-vehicle queries {rs[0]['n_new_vehicle']})", ""] + table(
            ["t", "overridden", "corrected", "harmed", "false_link", "net", "net with false links", "final accuracy"], rows) + [""]
    return L


def kp_lines(res: dict) -> List[str]:
    """Section Keypoints (docs/FULL_EVAL.md 4d.2): diagnostic only, the keypoints are not part of any score."""
    k = res["keypoints"]
    L = ["## Keypoints (diagnostic: the visible keypoints are not part of any score)", "",
         "- visible = visibility != 0 of the 31 keypoints of a crop, `n_vis` = their number. Pair of two crops: shared = |visible_q & visible_g|, union = "
         "|visible_q | visible_g|, kp_rate = shared / union (0 when the union is empty). A query against a track (or a query track against a candidate "
         "track) pools the crop pairs of the crops that make the score (kp_rate = total shared / total union; `n_vis` of a track = the mean over those crops). "
         "Columns: `per_query.csv` n_vis_q, n_vis_g_top1 / _correct (the correct track with the best cosine), kp_rate_top1 / _correct / _own; `gallery.csv` n_vis_mean, "
         "n_vis_parts; the sheets show `kp shared/union (rate)` in every cell and `nvis` under every thumbnail.",
         f"- Crops without keypoint information: {k['crops_no_keypoints']} of {k['crops']}. They are excluded: a crop pair counts only when both crops have "
         f"keypoints; (scored query, candidate) pairs without any such crop pair: {k['pairs_no_keypoints']} of {k['pairs']} (no kp_rate, not in the tables).", ""]
    if not k["n_records"]:
        return L + ["No scored query: no keypoint statistics.", ""]
    s, d = k["same_vehicle"], k["different_vehicle"]
    L += ["### kp_rate of same-vehicle and different-vehicle pairs (every scored query x every candidate, no gate; candidates without a GT identity are in neither class)", ""]
    L += table(["pairs", "n", "mean kp_rate"], [["same vehicle (correct candidate)", s["n"], pct(s["mean"])], ["different vehicle (candidates with a GT)", d["n"], pct(d["mean"])]])
    L += ["", f"AUC of kp_rate for same vs different vehicle: **{f4(k['auc'])}** (0.5 = no information; n/a when a class is empty).", ""]
    cols = ["bin", "scored", "tracker correct", "re-ID top-1 correct", "top-1 accuracy", "corrected", "harmed"]
    for key, title, order in (("by_kp_rate_correct", "kp_rate of the correct track (the track the query should match; best cosine among the correct ones)",
                               [n for *_, n in KP_RATE_BINS] + ["unknown"]),
                              ("by_min_n_vis", "min(n_vis of the query, n_vis of the correct track)", list(KP_BINS))):
        rows = [[b, x["n_scored"], x["own_correct"], x["top1_correct"], pct(x["top1_correct"] / x["n_scored"]), x["corrected"], x["harmed"]]
                for b in order if (x := k[key].get(b))]
        L += [f"### Re-ID top-1 by {title} (headline variant, no gate)", ""] + table(cols, rows) + [""]
    c, w = k["kp_rate_top1_correct"], k["kp_rate_top1_wrong"]
    L += ["### kp_rate to the top-1 track: top-1 correct against top-1 wrong", ""]
    L += table(["top-1", "n", "mean kp_rate"], [["correct", c["n"], pct(c["mean"])], ["wrong", w["n"], pct(w["mean"])]])
    L += ["", "Plot: `plots/keypoints.png`.", ""]
    return L


corrected_name = lambda outcome: outcome.replace("correctable", "corrected")     # fully / partly correctable -> fully / partly corrected
OUTCOME_ORDER = ("fully correctable", "partly correctable", "not correctable", "harmed", "no tracker error", "no candidate")


def problem_list_lines(res: dict, cfg: dict) -> List[str]:
    """Every evaluated problem with its outcome, the reason and the path of its sheet (= `problem_outcomes.csv`), corrected ones first."""
    rows = res["_outcomes"]["reid"]
    fused = {(r["video"], r["problem_id"]): r["outcome"] for r in res["_outcomes"].get("fused", [])}
    frame = {(x["video_id"], x["problem_id"]): x["frame"] for x in res["problem_status"]}
    L = ["## Problem list: corrected and not corrected problems", "",
         "One row per evaluated problem, grouped by the outcome of the headline variant (cosine re-ID, `mean`): fully corrected, partly corrected, not corrected, "
         "harmed, no tracker error, no candidate. `reason` says what happened to the tracker errors (the rank of the correct track when re-ID was wrong). "
         "`sheet` = path of the problem's sheet relative to this report (empty: no sheet written, see Sheets). Same data: `problem_outcomes.csv`.", ""]
    rows = sorted(rows, key=lambda r: (OUTCOME_ORDER.index(r["outcome"]), r["video"], r["problem_id"]))
    sheet = lambda r: (lambda path: f"[{path}]({path})" if path else "")(res["_sheet_of"].get((r["video"], r["problem_id"]), ""))
    head = ["problem", "video", "set", "type", "T", "outcome (reid)", "reason"] + (["outcome (fused)"] if fused else []) + ["sheet"]
    L += table(head, [[r["problem_id"], r["video"], r["set"], r["type"], frame.get((r["video"], r["problem_id"])), corrected_name(r["outcome"]), r["reason"]]
                      + ([corrected_name(fused.get((r["video"], r["problem_id"]), ""))] if fused else []) + [sheet(r)] for r in rows]) \
        if rows else ["No problem was evaluated."]
    return L + [""]


def acc_row(label: str, a: dict) -> list:
    return [*label.split("|"), a["problems"], a["fully correctable"], a["partly correctable"], a["not correctable"], a["harmed"], a["no tracker error"],
            a["no candidate"], pct(a["upper_bound"]), f"{pct(a['achieved'])} (n={a['with_tracker_error']})", pct(a["achieved_incl_partly"])]


ACC_COLS = ["videos", "type", "problems", "fully corrected", "partly corrected", "not corrected (re-ID wrong)", "harmed (tracker right, re-ID wrong)",
            "no tracker error", "no candidate", "upper bound", "achieved (fully corrected / problems with a tracker error and a candidate)",
            "achieved incl. partly"]


def accuracy_lines(res: dict, cfg: dict) -> List[str]:
    """The block at the top of every report: accuracy of the correction per problem (docs/FULL_EVAL.md 4d.3)."""
    inv = cfg["direction"] == "history_query"
    lam = res["lambda_choice"]["lambda"] if res["lambda_choice"] else None
    L = ["## Accuracy of the correction", "",
         f"Direction `{cfg['direction']}`: " + ("queries = the history tracks of the involved hypotheses, gallery = the post-event tracks." if inv else
                                              "queries = the post-event crops, gallery = the history tracks.") +
         " Problems = swap / switch problems that were evaluated (a gallery and a track-level query of an involved hypothesis exist); "
         f"{res['problems_skipped']} problem(s) were skipped (section Problems). Each problem is judged on its track-level queries (one per involved "
         "hypothesis, scored ones): **fully corrected** = every tracker error (own track wrong or absent) is put right by the re-ID top-1, **partly** = "
         "some, **not corrected** = none (re-ID wrong), **harmed** = no tracker error but the top-1 breaks a correct assignment, **no tracker error** = "
         "the tracker was right and re-ID agrees, **no candidate** = no scored query (GT missing or the vehicle is not in the gallery). "
         "(The classes `fully / partly / not correctable` of section What can be corrected.) `upper bound` = share of problems that have a correct track in the "
         "gallery; `achieved` = fully corrected problems / problems with a tracker error and a candidate (the argmax decision, no threshold). "
         "Selection bias: all problems are error events.", ""]
    for tag, name in (("reid", "cosine re-ID (variant `mean`, headline)"), ("fused", f"fused (lambda*={lam:g})" if lam is not None else "")):
        if tag not in res["accuracy"]:
            continue
        acc = res["accuracy"][tag]
        note = "no parameter is tuned on any video, so the all-videos rows are not in-sample." if tag == "reid" else \
            "lambda* was chosen on the validation videos: the `test` rows are held out, the `all` rows are in-sample for lambda*."
        L += [f"### {name}", "", note, ""]
        rows = [acc_row(f"test|{ty}", acc["test"][ty]) for ty in (*EVENT_TYPES, "both")] + \
               [acc_row(f"all" + (" (in-sample for lambda*)" if tag == "fused" else "") + f"|{ty}", acc["all"][ty]) for ty in (*EVENT_TYPES, "both")]
        L += table(ACC_COLS, rows) + [""]
        if acc["all"]["both"]["with_harmed_query"]:
            L += [f"{acc['all']['both']['with_harmed_query']} problem(s) have a harmed query (in any class); the class `harmed` counts only those without a tracker error.", ""]
    return L


def write_report(out: Path, res: dict, cfg: dict, extra: Sequence[str] = ()) -> None:
    agg = res["_agg"]
    inv = cfg["direction"] == "history_query"
    L = ["# Recovery evaluation: " + ("history tracks against the post-event tracks" if inv else "post-event crops against the history"), "",
         f"Dataset: `{cfg['dataset']}`. Templates: `{cfg['templates']}` (manifest sha256 `{cfg['manifest_sha256'][:12]}`). Direction: `{cfg['direction']}`. Problems: swap and switch "
         f"with a frame T. Videos evaluated: {len(res['videos_evaluated'])} (validation {res['per_set_videos'].get('validation', 0)}, test "
         f"{res['per_set_videos'].get('test', 0)}); without a template, skipped: {len(res['videos_skipped'])}"
         + (f" ({', '.join(res['videos_skipped'])})" if res["videos_skipped"] else "")
         + f"; no swap or switch problem with a frame, skipped: {len(res['videos_no_problems'])}"
         + (f" ({', '.join(res['videos_no_problems'])})" if res["videos_no_problems"] else "") + ".",
         f"Check from the labels: {res['event_check_line']} (still evaluated; see event_check in the track set's meta.json).", ""]
    L += accuracy_lines(res, cfg)
    L += ["## Decisions", ""]
    if inv:
        L += [f"- Queries (`--post-queries`, {cfg['queries']}): the history tracks of the {cfg['queries']} hypotheses = every such hypothesis with a crop in "
              f"T-{cfg['history_window']}..T-1 (all segments merged), one query per (problem, hypothesis), represented by {cfg['per_part']} sampled crop(s) from each of "
              f"{cfg['parts']} contiguous groups (start / mid / end) of equal crop count (fewer crops: all of them). Query identity = the most frequent GT among ALL window "
              "crops of the track (ties: the smaller id), purity = the share of the labelled window crops with it, `mixed` = purity < "
              f"{MIXED_PURITY:g} (ties are mixed); null GT = not scored. {res['unique_queries']['both']} unique query tracks in "
              f"{res['summary']['both']['mean']['none']['n_queries']} (problem, track) rows (swap {res['unique_queries']['swap']} / "
              f"{res['summary']['swap']['mean']['none']['n_queries']}, switch {res['unique_queries']['switch']} / "
              f"{res['summary']['switch']['mean']['none']['n_queries']}); the query tracks are the track-level queries, so `per_problem.csv` has the same rows.",
              "- **Selection bias**: the queries come only from the hypotheses of the swap / switch problems, i.e. from events that were selected because "
              "the tracker failed there. All tracker rates below are rates on error events, not on the tracker's whole output.",
              f"- Gallery (post-event tracks): every hypothesis (all segments merged) with a crop in T+{cfg['post_offset']} .. "
              f"T+{cfg['post_offset'] + cfg['post_frames'] - 1} is a candidate track represented by ALL its crops there. Identity / purity / `mixed` by the same rule "
              f"as the query tracks (over the post-event crops). A candidate is correct for a query when its identity equals the query identity; the `clean` rows "
              "leave out the queries whose track is `mixed` and those whose identity is the majority (or tied for it) of a mixed candidate.",
              "- Score = the mean cosine over all pairs (sampled query crop, candidate crop) (`mean`, headline; the unit embeddings are averaged, not re-normalised), the "
              "best pair (`max`), or the mean over the pairs of only the start / mid / end part of the query (`start`, `mid`, `end`). Ties go to the lowest "
              "hypothesis id. A query is scored when its identity is not null and a correct candidate exists.",
              f"- Distance gate (diagnostic): a candidate is allowed when the road position of its FIRST post-event crop is within {cfg['gate_m']} m + "
              f"{cfg['gate_speed_mps']} m/s x |first frame of the candidate - last frame of the query| / fps of the position of the query's last history crop "
              "(unknown = not gated); a scored query without a correct candidate left is a miss.",
              "- Tracker status of a query = the candidate with its own hypothesis id: `own_correct` (identity equals the query identity), `own_wrong`, `own_absent` "
              "(that hypothesis has no crop in the post-event window: the vehicle vanished, or the tracker gave the continuation another id). Tracker accuracy, linked "
              "= own_correct / (own_correct + own_wrong); overall = own_correct / scored. CORRECTED = tracker wrong or absent and re-ID top-1 right; HARMED = tracker "
              "right and re-ID top-1 wrong; net = corrected - harmed (the argmax decision **without a threshold**).",
              "- Re-ID top-1 and the tracker are compared on the same scored queries; a scored query always has its correct candidate in the gallery, so this "
              "measures whether re-ID can pick it out, not whether the vehicle reappears.",
              f"- Pixel distance (variants `dist`, `fused`): d_px = distance between the centre of the box of the query's LAST history crop and the centre of the box "
              f"of the candidate's FIRST post-event crop; gap = frames between the two. `offset` is always 0 (a query is a track), so the per-offset tables are not made.", ""]
    else:
        L += [f"- Queries: the crops of the {cfg['queries']} hypotheses (`--post-queries`) at frames T+{cfg['post_offset']} .. "
              f"T+{cfg['post_offset'] + cfg['post_frames'] - 1} that exist; each crop is a query with its own per-crop GT (null = not scored). A query is "
              "counted once per problem, so the same crop can be a query of two problems (a shared hypothesis or T) with different verdicts: "
              f"{res['unique_queries']['both']} unique query crops in {res['summary']['both']['mean']['none']['n_queries']} (problem, crop) rows "
              f"(swap {res['unique_queries']['swap']} / {res['summary']['swap']['mean']['none']['n_queries']}, switch {res['unique_queries']['switch']} / "
              f"{res['summary']['switch']['mean']['none']['n_queries']}). Track-level queries (one per involved hypothesis: mean of its post crops) are in "
              "`per_problem.csv` and the track-level table.",
              "- **Selection bias**: the queries come only from the hypotheses of the swap / switch problems, i.e. from events that were selected because "
              "the tracker failed there. All tracker rates below are rates on error events, not on the tracker's whole output.",
              f"- Gallery: every hypothesis (all segments merged) with a crop in T-{cfg['history_window']}..T-1, represented by {cfg['per_part']} sampled "
              f"crop(s) from each of {cfg['parts']} contiguous groups (start / mid / end) of equal crop count; fewer crops: all of them. The sampled crops are the "
              "representation used for the scores. Track identity = the most frequent GT among ALL crops of the track in the history window (ties: the "
              "smaller id), purity = the share of the labelled window crops with that identity (the purity of the sampled crops is an extra column of "
              f"`gallery.csv`). A track with purity < {MIXED_PURITY:g} (every tie is one) is `mixed`. A track is correct for a query when its identity "
              "equals the query GT; the `clean` rows leave out the queries whose GT is the majority (or tied for it) of a mixed track.",
              "- Score: cosine of the query to the mean of the unit embeddings of the sampled crops (`mean`, headline), the best sampled crop (`max`), or "
              "the mean of only the start / mid / end part. Ties go to the lowest hypothesis id. A query is scored when its GT is not null and a "
              "correct track exists.",
              f"- Distance gate (diagnostic): a track is a candidate when its last window crop is within {cfg['gate_m']} m + {cfg['gate_speed_mps']} m/s x "
              "(query frame - its last frame) / fps of the query (unknown = not gated); a scored query without a correct candidate is a miss.",
              "- Tracker status of a query = its own hypothesis in the gallery: `own_correct` (identity equals the GT), `own_wrong` (wrong link), "
              "`own_absent` (no crop in the history window: the tracker started a new track, fragmentation / no link). Tracker accuracy, linked tracks = "
              "own_correct / (own_correct + own_wrong); overall = own_correct / scored. CORRECTED = tracker wrong or absent and re-ID top-1 right; HARMED = tracker right and re-ID top-1 wrong; "
              "net = corrected - harmed. This is the argmax decision **without a threshold**; the threshold table shows the effect of a minimum score.",
              "- Re-ID top-1 and the tracker are compared on the same scored queries; the gallery always contains the correct track of a scored query "
              "(it is the history of the vehicle), so this measures whether re-ID can pick it out, not whether it exists.", ""]
    L += ["## Headline (variant mean, no gate)", ""]
    L += ["### all queries", ""] + table(HEAD_COLS, headline_rows(agg, HEAD, "none"))
    L += ["", "### clean queries (" + ("the queries whose own track is mixed and those whose GT is the majority, or tied for it, of a mixed candidate are left out" if inv else
          "the queries whose GT is the majority, or tied for it, of a mixed gallery track are left out") + ")", ""]
    L += table(HEAD_COLS, headline_rows(agg, HEAD, "none", "clean"))
    L += ["", "### all queries, distance gate (diagnostic)", ""] + table(HEAD_COLS, headline_rows(agg, HEAD, "gated"))
    L += ["", "## Correction tables: tracker status x re-ID top-1 (variant mean, no gate)", ""]
    for ty in (*EVENT_TYPES, "both"):
        m = metrics_of(agg_sum(agg, type=None if ty == "both" else ty, variant=HEAD, gate="none"))
        L += [f"### {ty} (n scored {m['n_scored']})", ""]
        L += table(["tracker status", "re-ID top-1 correct", "re-ID top-1 wrong", "total"],
                   [[s.replace("_", " "), m["table"][s]["top1_correct"], m["table"][s]["top1_wrong"],
                     m["table"][s]["top1_correct"] + m["table"][s]["top1_wrong"]] for s in STATUSES])
        L += ["", f"Corrected {m['corrected']} (own wrong {m['table']['own_wrong']['top1_correct']}, own absent {m['table']['own_absent']['top1_correct']}), "
                  f"harmed {m['harmed']}, net {m['net']:+d}.", ""]
    if not inv:
        L += ["## By frame offset after the event (variant mean, no gate; scored queries)", ""]
        for ty in (*EVENT_TYPES, "both"):
            rows = []
            for k in range(cfg["post_frames"]):
                m = metrics_of(agg_sum(agg, type=None if ty == "both" else ty, offset=k, variant=HEAD, gate="none"))
                rows.append([f"+{k}", m["n_queries"], m["n_scored"], m["own_correct"], m["own_wrong"], m["own_absent"],
                             rate(m["tracker_acc_linked"], m["own_correct"] + m["own_wrong"]), rate(m["tracker_acc"], m["n_scored"]),
                             rate(m["top1"], m["n_scored"]), m["corrected"], m["harmed"], f"{m['net']:+d}"])
            L += [f"### {ty}", ""] + table(["offset", "queries", "scored", "own correct", "own wrong", "own absent", "tracker acc, linked",
                                             "tracker acc, overall", "re-ID top-1", "corrected", "harmed", "net"], rows) + [""]
    L += ["## By variant: which part of the history helps (both types; dist / fused = section Distance factor)", ""]
    for gate in GATES:
        rows = []
        for v in ("start", "mid", "end", "mean", "max") + (("dist", fused_name(res["lambda_choice"]["lambda"])) if cfg["distance_factor"] else ()):
            m = metrics_of(agg_sum(agg, variant=v, gate=gate))
            rows.append([v, m["n_scored"], rate(m["top1"], m["n_scored"]), pct(m["top3"]), f4(m["mean_rank"]), m["corrected"], m["harmed"], f"{m['net']:+d}"])
        L += [f"### {'no gate' if gate == 'none' else 'distance gate (diagnostic)'}", ""] + table(
            ["variant", "scored", "re-ID top-1", "top-3", "mean rank", "corrected", "harmed", "net"], rows) + [""]
    if cfg["distance_factor"]:
        L += distance_lines(res, cfg)
    L += [f"## Threshold: override the tracker only if the re-ID score >= t (variant mean, no gate, {qkind(cfg)} queries)", "",
          "Override = the top-1 track is not the own track, its score >= t and the own score (-inf if absent) is strictly lower; otherwise the "
          "tracker's assignment stays. `none` = no threshold (equal to the argmax tables except for exact ties). Full sweep: `threshold.csv`.", "",
          "- `net` = corrected - harmed. It counts no cost for linking a vehicle that is really new, so it is flat and favours t = 0.",
          "- `false_link` = queries that are NOT scored because no correct gallery track exists, whose tracker status is `own_absent` and whose GT "
          + ("is given (a vanished vehicle, with no crop in the post-event window), and whose top-1 score is >= t: re-ID would link each of them to a wrong "
             "post-event track. " if inv else "is given (a new vehicle, not in the history), and whose top-1 score is >= t: re-ID would link each of them to a "
             "wrong history track. ") + "`net with false links` = corrected - harmed - false_link: the net that pays for them.", ""]
    for ty in (*EVENT_TYPES, "both"):
        un = res["unscored"][ty]
        L += [f"Unscored {ty} queries: {un['total']} (no GT {un['no_gt']}; GT given but no correct track in the gallery {un['no_correct_track']}: "
              f"own_absent = {'vanished' if inv else 'new'} vehicle, the false-link risk, **{un['new_vehicle']}**; own_wrong {un['no_correct_other']}).", ""]
    for ty in (*EVENT_TYPES, "both"):
        rows = [[("none" if r["threshold"] is None else f"{r['threshold']:.2f}"), r["overridden"], r["corrected"], r["harmed"], r["false_link"],
                 f"{r['net']:+d}", f"{r['net_with_false_links']:+d}", pct(r["accuracy"])]
                for r in res["threshold"][ty] if r["threshold"] in REPORT_THRESHOLDS]
        L += [f"### {ty} (n scored {res['threshold'][ty][0]['n_scored']}, new-vehicle queries {res['threshold'][ty][0]['n_new_vehicle']})", ""] + table(
            ["t", "overridden", "corrected", "harmed", "false_link", "net", "net with false links", "final accuracy"], rows) + [""]
    tl = res["track_level"]
    L += ["## Track-level queries (one per involved hypothesis: " + ("its history track" if inv else "mean of its post crops") + ", variant mean, no gate)", ""]
    L += table(["type", "queries", "scored", "tracker correct", "re-ID top-1 correct", "corrected", "harmed"],
               [[ty, v["n"], v["scored"], v["own_correct"], v["top1_correct"], v["corrected"], v["harmed"]] for ty, v in tl.items()])
    L += ["", "## Per set", ""]
    rows = []
    for sname in sorted(res["per_set_videos"]):
        for ty in (*EVENT_TYPES, "both"):
            m = metrics_of(agg_sum(agg, set=sname, type=None if ty == "both" else ty, variant=HEAD, gate="none"))
            rows.append([sname, ty, m["n_scored"], f"{m['own_correct']} / {m['own_wrong']} / {m['own_absent']}", rate(m["tracker_acc"], m["n_scored"]),
                         rate(m["top1"], m["n_scored"]), m["corrected"], m["harmed"], f"{m['net']:+d}"])
    L += table(["set", "type", "scored", "own correct / wrong / absent", "tracker accuracy", "re-ID top-1", "corrected", "harmed", "net"], rows)
    L += ["", "## Per video and speed check", "",
          "Median own-track speed: consecutive crops of one hypothesis with reliable positions, d / frame gap x fps; a warning when it is above "
          f"the gate speed {cfg['gate_speed_mps']} m/s (the gate is tighter than the vehicles move: check the video fps)."]
    rows = []
    for v in res["videos"]:
        m = v["both"]
        rows.append([v["video_id"], v["set"], v["n_problems"], m["n_scored"], f"{m['own_correct']} / {m['own_wrong']} / {m['own_absent']}",
                     rate(m["tracker_acc"], m["n_scored"]), rate(m["top1"], m["n_scored"]),
                     m["corrected"], m["harmed"], f"{v['fps']:g}", v["fps_source"],
                     "n/a" if v["median_speed_mps"] is None else f"{v['median_speed_mps']:.1f}"])
    L += [""] + table(["video", "set", "problems", "scored", "own correct / wrong / absent", "tracker accuracy", "re-ID top-1", "corrected", "harmed", "fps", "fps from", "median own-track speed (m/s)"], rows)
    for v in res["videos"]:
        if v["speed_warning"]:
            L += ["", f"WARNING {v['video_id']}: median own-track speed {v['median_speed_mps']:.1f} m/s is above the gate speed {cfg['gate_speed_mps']} m/s."]
    st = res["problem_status"]
    skipped = [p for p in st if p["reason"]]
    L += ["", f"## Problems: {len(st)} evaluated or skipped, {len(skipped)} skipped", ""]
    if skipped:
        L += table(["video", "problem", "type", "T", "hypo_ids", "reason"],
                   [[p["video_id"], p["problem_id"], p["type"], p["frame"], p["hypo_ids"], p["reason"]] for p in skipped[:60]])
        if len(skipped) > 60:
            L += ["", f"... and {len(skipped) - 60} more (metrics.json, `problem_status`)."]
    else:
        L += ["none skipped"]
    L += [""] + kp_lines(res) + problem_list_lines(res, cfg) + list(extra)
    sh = res["sheets"]
    L += ["", "## Sheets", ""] + [no_sheets_line(sh)] * (not sh["n"])
    if sh["n"]:
        L += [f"{sh['n']} sheets in `sheets/<video>/<problem_id>.jpg` (index: `sheets/<video>/index.md`; "
              + ("rows = the history track of each involved hypothesis, columns = the post-event tracks" if inv else
                 f"rows = up to {cfg['sheet_queries']} post-event crops per involved hypothesis, columns = the history tracks")
              + "; a gallery of more than 16 tracks is split in parts `_p2.jpg`, ...)."]
        if sh["dropped"]:
            L += ["", f"`--max-sheets {cfg['max_sheets']}`: {sh['n']} sheets written, {sh['dropped']} dropped by the cap."]
        L += [f"- {v}: {x['n']} sheets" + (f"; {x['dropped']} dropped by --max-sheets" if x["dropped"] else "") + (f"; {x['note']}" if x["note"] else "")
              for v, x in sh["videos"].items() if x["note"] or x["dropped"]]
    L += [f"- {v}: sheets not written ({x['error']})" for v, x in sh["videos"].items() if x.get("error")]
    L += [""]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")


def csv_write(path: Path, rows: List[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["empty"], restval="")
        w.writeheader()
        w.writerows(rows)


def flat(m: dict) -> dict:
    return {k: v for k, v in m.items() if k != "table"} | {f"{s}_{k}": m["table"][s][k] for s in STATUSES for k in ("top1_correct", "top1_wrong")}


def write_csvs(out: Path, res: dict, cfg: dict) -> None:
    agg = res["_agg"]
    for name, dims in (("per_video.csv", ("set", "video")), ("per_set.csv", ("set",))):
        keys = sorted({tuple(k[KEYS.index(d)] for d in dims) for k in agg})
        rows = []
        for kv in keys:
            for ty in (*EVENT_TYPES, "both"):
                for v in res["variants"]:
                    for g in GATES:
                        for sub in SUBSETS:
                            rows.append({**dict(zip(dims, kv)), "type": ty, "variant": v, "gate": g, "subset": sub,
                                         **flat(metrics_of(agg_sum(agg, **dict(zip(dims, kv)), type=None if ty == "both" else ty, variant=v, gate=g,
                                                                   subset=sub)))})
        if name == "per_set.csv":
            for ty in (*EVENT_TYPES, "both"):
                for v in res["variants"]:
                    for g in GATES:
                        for sub in SUBSETS:
                            rows.append({"set": "total", "type": ty, "variant": v, "gate": g, "subset": sub,
                                         **flat(metrics_of(agg_sum(agg, type=None if ty == "both" else ty, variant=v, gate=g, subset=sub)))})
        csv_write(out / name, rows)
    csv_write(out / "threshold.csv", [{"type": ty, **r} for ty, rs in res["threshold"].items() for r in rs])
    if cfg["distance_factor"]:
        csv_write(out / "threshold_fused.csv", [{"type": ty, "lambda": res["lambda_choice"]["lambda"], "basis": "all videos, in-sample for lambda*", **r} for ty, rs in res["threshold_fused"].items() for r in rs])


def plots(out: Path, res: dict, cfg: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from reid_eval.plots import BLUE, GREY, INK2, ORANGE, _style
    GREEN, REDC = "#2e8b57", "#c0392b"
    (out / "plots").mkdir(parents=True, exist_ok=True)
    agg = res["_agg"]
    types = (*EVENT_TYPES, "both")
    ms = {ty: metrics_of(agg_sum(agg, type=None if ty == "both" else ty, variant=HEAD, gate="none")) for ty in types}

    def stacked(ax, names, mets, title):
        x = np.arange(len(names))
        n = np.array([max(m["n_scored"], 1) for m in mets], float)
        corrected = np.array([m["corrected"] for m in mets]) / n
        harmed = np.array([m["harmed"] for m in mets]) / n
        right = np.array([m["both_right"] for m in mets]) / n
        wrong = np.array([m["both_wrong"] for m in mets]) / n
        ax.bar(x, corrected, color=GREEN, label="corrected")
        ax.bar(x, harmed, bottom=corrected, color=REDC, label="harmed")
        ax.bar(x, right, bottom=corrected + harmed, color=GREY, label="unchanged, both right")
        ax.bar(x, wrong, bottom=corrected + harmed + right, color="#6e6d68", label="unchanged, both wrong")
        for i, m in enumerate(mets):
            ax.text(i, 1.01, f"n={m['n_scored']}\nnet {m['net']:+d}", ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=7, rotation=30 if len(names) > 4 else 0)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("share of scored queries", fontsize=8)
        ax.set_title(title, fontsize=9, color=INK2)
        ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
        _style(ax)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    stacked(ax, list(types), [ms[t] for t in types], "Corrected / harmed / both right / both wrong (mean, no gate)")
    fig.tight_layout()
    fig.savefig(out / "plots" / "corrections_by_type.png", dpi=120)
    plt.close(fig)

    if cfg["direction"] == "post_query":                                    # history_query has no offsets: a query is a track
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
        for ax, ty in zip(axes, types):
            ks = range(cfg["post_frames"])
            mm = [metrics_of(agg_sum(agg, type=None if ty == "both" else ty, offset=k, variant=HEAD, gate="none")) for k in ks]
            ax.plot(ks, [np.nan if m["top1"] is None else m["top1"] for m in mm], color=BLUE, marker="o", label="re-ID top-1")
            ax.plot(ks, [np.nan if m["tracker_acc"] is None else m["tracker_acc"] for m in mm], color=ORANGE, marker="s", label="tracker accuracy, overall")
            ax.plot(ks, [np.nan if m["tracker_acc_linked"] is None else m["tracker_acc_linked"] for m in mm], color=ORANGE, marker="s", ls="--", mfc="white",
                    label="tracker accuracy, linked tracks")
            ax2 = ax.twinx()
            ax2.plot(ks, [m["n_scored"] for m in mm], color=GREY, ls=":", lw=0.9)
            ax2.set_ylabel("n scored (dotted)", fontsize=7)
            ax2.set_ylim(bottom=0)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel("frame offset after the event", fontsize=8)
            ax.set_title(f"{ty}", fontsize=9, color=INK2)
            ax.legend(fontsize=7, frameon=False, loc="lower left")
            _style(ax)
        fig.tight_layout()
        fig.savefig(out / "plots" / "top1_vs_offset.png", dpi=120)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    names = ("start", "mid", "end", "mean", "max")
    for ax, gate in zip(axes, GATES):
        w = 0.27
        for i, ty in enumerate(types):
            mm = [metrics_of(agg_sum(agg, type=None if ty == "both" else ty, variant=v, gate=gate)) for v in names]
            ax.bar(np.arange(len(names)) + (i - 1) * w, [m["top1"] or 0 for m in mm], w, label=ty, color=(BLUE, ORANGE, GREY)[i])
            for j, m in enumerate(mm):
                ax.text(j + (i - 1) * w, (m["top1"] or 0) + 0.01, str(m["n_scored"]), ha="center", fontsize=5.5)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("re-ID top-1 (n at the bars)", fontsize=8)
        ax.set_title("Top-1 by part of the history" + ("" if gate == "none" else " (distance gate)"), fontsize=9, color=INK2)
        ax.legend(fontsize=7, frameon=False)
        _style(ax)
    fig.tight_layout()
    fig.savefig(out / "plots" / "top1_by_variant.png", dpi=120)
    plt.close(fig)

    def thr_plot(key: str, title: str, fname: str) -> None:
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
        for ax, ty in zip(axes, types):
            rs = [r for r in res[key][ty] if r["threshold"] is not None]
            ts = [r["threshold"] for r in rs]
            ax.plot(ts, [r["corrected"] for r in rs], color=GREEN, label="corrected")
            ax.plot(ts, [r["harmed"] for r in rs], color=REDC, label="harmed")
            ax.plot(ts, [r["false_link"] for r in rs], color="#8e44ad", label="false_link")
            ax.plot(ts, [r["net"] for r in rs], color=INK2, lw=2, label="net")
            ax.plot(ts, [r["net_with_false_links"] for r in rs], color=INK2, lw=2, ls="--", label="net with false links")
            ax.axhline(0, color=GREY, lw=0.6)
            ax.set_xlabel(f"minimum {title} score t to override the tracker", fontsize=8)
            ax.set_ylabel("queries", fontsize=8)
            ax.set_title(f"{ty} (n scored {res[key][ty][0]['n_scored']})", fontsize=9, color=INK2)
            ax.legend(fontsize=7, frameon=False)
            _style(ax)
        fig.tight_layout()
        fig.savefig(out / "plots" / fname, dpi=120)
        plt.close(fig)

    thr_plot("threshold", "cosine", "net_vs_threshold.png")
    if cfg["distance_factor"]:
        thr_plot("threshold_fused", f"fused (lambda*={res['lambda_choice']['lambda']:g})", "net_vs_threshold_fused.png")
        lambda_plot(out, res, cfg, plt)

    vids = res["videos"]
    fig, ax = plt.subplots(figsize=(max(5.5, 0.5 * len(vids) + 3), 3.8))
    stacked(ax, [v["video_id"] for v in vids], [v["both"] for v in vids], "Per video: corrected / harmed / both right / both wrong")
    fig.tight_layout()
    fig.savefig(out / "plots" / "per_video.png", dpi=120)
    plt.close(fig)
    if res["keypoints"]["n_records"]:
        kp_plot(out, res, plt)


def kp_plot(out: Path, res: dict, plt) -> None:
    """plots/keypoints.png: kp_rate of same / different vehicle pairs, and the top-1 accuracy by kp_rate of the correct track and by min(n_vis)."""
    from reid_eval.plots import BLUE, GREY, INK2, ORANGE, _style
    k, kp = res["keypoints"], res["_kp"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    ax = axes[0]
    for arr, colour, label in ((np.frombuffer(kp.same, np.float32), BLUE, "same vehicle"), (np.frombuffer(kp.diff, np.float32), ORANGE, "different vehicle")):
        if len(arr):
            ax.hist(arr, bins=np.linspace(0, 1, 11), weights=np.full(len(arr), 1 / len(arr)), color=colour, alpha=0.6, label=f"{label} (n={len(arr)})")
    ax.set_xlabel("kp_rate = shared / union visible keypoints", fontsize=8)
    ax.set_ylabel("share of pairs", fontsize=8)
    ax.set_title(f"kp_rate of the pairs (AUC same / different = {f4(k['auc'])})", fontsize=9, color=INK2)
    ax.legend(fontsize=7, frameon=False)
    _style(ax)
    for ax, key, order, xl in ((axes[1], "by_kp_rate_correct", [n for *_, n in KP_RATE_BINS] + ["unknown"], "kp_rate to the correct track"),
                               (axes[2], "by_min_n_vis", list(KP_BINS), "min(n_vis query, n_vis correct track)")):
        names = [b for b in order if b in k[key]]
        acc = [k[key][b]["top1_correct"] / k[key][b]["n_scored"] for b in names]
        ax.bar(range(len(names)), acc, color=BLUE)
        for i, b in enumerate(names):
            ax.text(i, acc[i] + 0.02, f"n={k[key][b]['n_scored']}\ncorr {k[key][b]['corrected']} harm {k[key][b]['harmed']}", ha="center", fontsize=6.5, color=GREY)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, fontsize=8)
        ax.set_ylim(0, 1.25)
        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel("re-ID top-1 accuracy", fontsize=8)
        ax.set_title("Top-1 accuracy (headline variant)", fontsize=9, color=INK2)
        _style(ax)
    fig.tight_layout()
    fig.savefig(out / "plots" / "keypoints.png", dpi=120)
    plt.close(fig)


def lambda_plot(out: Path, res: dict, cfg: dict, plt) -> None:
    """Corrected / harmed / net (counts) and top-1 against lambda, per type; dashed = the `dist`-only variant, dotted line = lambda*."""
    from reid_eval.plots import BLUE, GREY, INK2, ORANGE, _style
    agg, lam = res["_agg"], res["lambda_choice"]["lambda"]
    xs = np.arange(len(cfg["lambdas"]))
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.4), sharex=True)
    for c, ty in enumerate((*EVENT_TYPES, "both")):
        where = {"type": None if ty == "both" else ty, "gate": "none"}
        ms = [metrics_of(agg_sum(agg, variant=fused_name(l), **where)) for l in cfg["lambdas"]]
        d = metrics_of(agg_sum(agg, variant="dist", **where))
        top, bot = axes[0, c], axes[1, c]
        for key, colour, label in (("corrected", "#008a17", "corrected"), ("harmed", "#ec4647", "harmed"), ("net", INK2, "net")):
            top.plot(xs, [m[key] for m in ms], marker="o", color=colour, lw=2 if key == "net" else 1.5, label=label)
        top.axhline(d["net"], color=ORANGE, ls="--", lw=1, label="net, dist only")
        bot.plot(xs, [np.nan if m["top1"] is None else m["top1"] for m in ms], marker="o", color=BLUE, label="fused top-1")
        bot.axhline(d["top1"] or 0, color=ORANGE, ls="--", lw=1, label="dist only")
        bot.set_xticks(xs)
        bot.set_xticklabels([f"{l:g}" for l in cfg["lambdas"]], fontsize=8)
        bot.set_xlabel("lambda (100 px = lambda cosine units); 0 = cosine only", fontsize=8)
        top.set_ylabel("queries (all videos, in-sample for lambda*)", fontsize=8)
        bot.set_ylabel("top-1 over scored queries", fontsize=8)
        bot.set_ylim(0, 1.02)
        top.set_title(f"{ty} (n scored {ms[0]['n_scored']})", fontsize=9, color=INK2)
        for ax in (top, bot):
            if lam in cfg["lambdas"]:
                ax.axvline(cfg["lambdas"].index(lam), color=GREY, ls=":", lw=1)
            _style(ax)
    fig.suptitle(f"Fused matching against lambda; dotted line = lambda* = {lam:g} (chosen on {res['lambda_choice']['basis']})", fontsize=9, color=INK2)
    handles = [h for ax in (axes[0, 0], axes[1, 0]) for h in zip(*ax.get_legend_handles_labels())]   # one legend below the panels: nothing to overlap
    fig.legend(*zip(*handles), loc="lower center", ncol=len(handles), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "plots" / "lambda_sweep.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- run

def swap_switch_problems(dataset: Path, vid: str) -> List[dict]:
    meta = json.loads((dataset / "videos" / vid / "meta.json").read_text(encoding="utf-8"))
    return [p for p in meta.get("problems", []) if p.get("frame") is not None and p.get("type") in EVENT_TYPES]


def load_ctx(dataset: Path, vid: str, tfile: Path, name: str) -> dict:
    """One video: crops, unit embeddings, the frame index (frame -> crops sorted by crop_uid) and the fps."""
    meta, crops, emb = load_video(dataset, vid, tfile, name)
    fps_meta = (meta.get("crop_params") or {}).get("effective_fps")
    by_frame: Dict[int, List[Crop]] = {}                 # one index per video: the gallery and the queries read only their frames
    for c in sorted(crops.values(), key=lambda c: (c.frame, c.crop_uid)):
        by_frame.setdefault(c.frame, []).append(c)
    return {"crops": crops, "U": {uid: unit(e) for uid, e in emb.items()}, "by_frame": by_frame, "fps": float(fps_meta or DEFAULT_FPS),
            "fps_source": "meta effective_fps" if fps_meta else f"default {DEFAULT_FPS:g} (effective_fps missing)"}


@dataclass
class RQ:
    """One query of a problem: a post-event crop, the mean of an involved hypothesis' post crops, or (history_query) a history track."""
    crop: Crop                       # frame, hypo, identity (= the query's GT), position, bbox and the box / camera fields of its row
    qu: object                       # unit vector (post_query) or the unit matrices of the sampled crops per part (history_query)
    qcrops: List[Crop]               # the crops the query is made of (keypoints)
    offset: int
    track: Optional[Track] = None    # history_query: the history track

    @property
    def frame(self) -> int:
        return self.crop.frame

    @property
    def crop_uid(self) -> str:
        return self.crop.crop_uid


@dataclass
class Setup:
    T: int
    inv: List[int]                   # involved hypotheses
    tracks: List[Track]              # the gallery: history tracks (post_query) or post-event tracks (history_query)
    f0: int
    f1: int                          # post-event frames T+offset .. T+offset+post-1
    queries: List[RQ]
    track_queries: List[RQ]          # post_query: one per involved hypothesis (mean of its post crops); history_query: none (the queries are tracks)
    post: Dict[int, List[Crop]]      # post_query: the post crops by hypothesis
    gallery_kw: dict                 # keyword arguments of Gallery
    why_no_gallery: str
    why_no_query: str


ALL_CROPS = 10 ** 9                  # per_part of the post-event tracks: every crop is a candidate crop


def problem_setup(ctx: dict, p: dict, sp: dict) -> Setup:
    """Gallery and queries of one problem (docs/FULL_EVAL.md 4c and 4d): post_query = post-event crops against the history tracks; history_query = the
    history tracks of the involved hypotheses (their sampled crops) against the post-event tracks (all their crops)."""
    T, inv = int(p["frame"]), [int(h) for h in dict.fromkeys(p["hypo_ids"])]
    f0, f1 = T + sp["offset"], T + sp["offset"] + sp["post"] - 1
    by, U, win = ctx["by_frame"], ctx["U"], sp["window"]
    if sp["direction"] == "history_query":
        cands = tracks_in(by, range(f0, f1 + 1), sp["parts"], ALL_CROPS)
        qs = []
        for t in build_tracks(by, T, win, sp["parts"], sp["per_part"]):
            if sp["queries"] == "all" or t.hypo in inv:
                sampled = [c for part in t.parts for c in part]
                nv = mean_visible(sampled)
                qs.append(RQ(replace(t.last, identity=t.identity, n_visible=None if nv is None else int(round(nv))),
                             [np.stack([U[c.crop_uid] for c in part]) for part in t.parts], sampled, 0, t))
        return Setup(T, inv, cands, f0, f1, qs, [], {}, {"anchor": "first", "name": "post-event crops"},
                     f"no post-event track: no crop in frames {f0}..{f1}", f"no history track of the {sp['queries']} hypotheses in T-{win}..T-1")
    tracks = build_tracks(by, T, win, sp["parts"], sp["per_part"])
    qc = [c for f in range(f0, f1 + 1) for c in by.get(f, ()) if sp["queries"] == "all" or c.hypo in inv]
    post: Dict[int, List[Crop]] = {}
    for c in qc:
        post.setdefault(c.hypo, []).append(c)
    qs = [RQ(c, U[c.crop_uid], [c], c.frame - f0) for c in sorted(qc, key=lambda c: (c.frame, c.hypo, c.crop_uid))]
    # track-level queries: one per involved hypothesis, no position (ungated), the box and frame of its first post crop
    tq = [RQ(replace(pc[0], identity=query_identity(pc), position=None), unit(np.mean([U[c.crop_uid] for c in pc], 0)), pc, 0)
          for h in inv if (pc := post.get(h))]
    return Setup(T, inv, tracks, f0, f1, qs, tq, post, {}, f"no gallery track: no crop in T-{win}..T-1",
                 f"no post-event crop of the {sp['queries']} hypotheses in frames {f0}..{f1}")


def choose_lambda(agg: dict, lambdas: Sequence[float]) -> dict:
    """lambda* = the best net (corrected - harmed, ties to the smaller lambda) of the fused variant on the validation videos; no
    validation query scored: on all queries (in-sample)."""
    nets = lambda **where: {l: metrics_of(agg_sum(agg, variant=fused_name(l), gate="none", **where))["net"] for l in lambdas}
    val = nets(set="validation")
    in_sample = not any(metrics_of(agg_sum(agg, variant=fused_name(l), gate="none", set="validation"))["n_scored"] for l in lambdas)
    basis = nets() if in_sample else val
    return {"lambda": min(lambdas, key=lambda l: (-basis[l], l)), "basis": "all (in-sample)" if in_sample else "validation",
            "in_sample": in_sample, "net_by_lambda": {f"{l:g}": n for l, n in basis.items()}}


def fused_grid(items) -> tuple:
    """Thresholds for the fused score: none + 21 equal steps from the lowest to the highest top-1 score of the scored queries."""
    a = np.asarray(items, float).reshape(-1, 5)
    return (None,) if not len(a) else (None, *(round(float(t), 3) for t in np.linspace(a[:, 0].min(), a[:, 0].max(), 21)))


def gallery_row(t: Track, vid: str, split_name: str, p: dict, T: int, inv: List[int]) -> dict:
    parts = [mean_visible(pt) for pt in t.parts]
    nv = mean_visible(t.crops)
    return {"video": vid, "set": split_name, "problem_id": p["problem_id"], "type": p["type"], "T": T, "hypo": t.hypo, "involved": int(t.hypo in inv),
            "n_window_crops": len(t.crops), "identity": t.identity, "purity": round(t.purity, 4), "sampled_purity": round(t.sampled_purity, 4),
            "mixed": int(t.mixed), "tied_identities": ";".join(t.tied), "crops_per_part": ";".join(map(str, t.n_per_part)), "last_crop_uid": t.last.crop_uid,
            "anchor_crop_uid": None, "n_vis_mean": None if nv is None else round(nv, 2),
            "n_vis_parts": ";".join("-" if x is None else f"{x:.1f}" for x in parts), **track_cols(t, "")}


class KpStats:
    """Keypoint diagnostics of one run (docs/FULL_EVAL.md 4d.2): the kp_rate of every (scored query, candidate) pair, split into same / different
    vehicle, and one record per scored query for the tables by bin."""

    def __init__(self):
        self.same, self.diff = array("f"), array("f")
        self.pairs = self.pairs_no_kp = 0
        self.crops = self.crops_no_kp = 0
        self.records: List[tuple] = []          # (set, type, own status, top-1 correct, kp_rate_correct, min n_vis, kp_rate_top1)

    def add_crops(self, crops) -> None:
        self.crops += len(crops)
        self.crops_no_kp += sum(c.vis is None for c in crops)

    def add_query(self, res: dict, row: dict, split_name: str, ty: str, tracks: Sequence[Track]) -> None:
        if "kp" not in res or not res["scored"]:
            return
        rate, corr = res["kp"]["rate"], res["correct"]
        ok = ~np.isnan(rate)
        self.same.extend(rate[ok & corr].tolist())
        known = np.array([t.identity is not None for t in tracks], bool)       # a candidate without GT is neither the same nor a different vehicle
        self.diff.extend(rate[ok & ~corr & known].tolist())
        self.pairs += len(rate)
        self.pairs_no_kp += int((~ok).sum())
        nv = [row.get("n_vis_q"), row.get("n_vis_g_correct")]
        self.records.append((split_name, ty, res["status"], bool(res[(HEAD, "none")]["top1_correct"]), row.get("kp_rate_correct"),
                             None if None in nv else min(nv), row.get("kp_rate_top1")))


def run_direction(dataset: Path, templates: Path, out: Path, post_frames: int = 10, post_offset: int = 0, history_window: int = 60, parts: int = 3,
                  per_part: int = 2, queries: str = "involved", gate_m: float = 3.0, gate_speed: float = 40.0, make_plots: bool = True,
                  sheets: bool = True, sheet_queries: int = 6, max_sheets: Optional[int] = None, videos_dir: Optional[Path] = None,
                  annotation_dir: Optional[Path] = None, lambdas: Sequence[float] = DEFAULT_LAMBDAS, dist_scale_px: float = DIST_SCALE_PX,
                  distance_factor: bool = True, make_correctability: bool = True, direction: str = "post_query") -> dict:
    dataset, templates, out = Path(dataset), Path(templates), Path(out)
    check_out_dir(out)
    if (out / "report.md").exists():
        raise SystemExit(f"{out / 'report.md'} exists; give a new --out (nothing is overwritten)")
    if direction not in DIRECTIONS:
        raise SystemExit(f"need --direction {'|'.join(DIRECTIONS)}|both")
    if queries not in ("involved", "all") or min(post_frames, history_window, parts, per_part, sheet_queries) < 1 or post_offset < 0:
        raise SystemExit("need --post-queries involved|all, --post-frames, --history-window, --parts, --per-part, --sheet-queries >= 1 and --post-offset >= 0")
    lambdas = tuple(float(l) for l in lambdas)
    if distance_factor and (not lambdas or min(lambdas) < 0 or len(set(lambdas)) != len(lambdas) or dist_scale_px <= 0):
        raise SystemExit("need --lambdas: distinct values >= 0, and --dist-scale-px > 0")
    tpl_files = {f.stem: (s, f) for s in SETS for f in sorted((templates / s).glob("*.npz"))}
    if not tpl_files:
        raise SystemExit(f"no templates (validation/*.npz, test/*.npz) in {templates}")
    ids = sorted(p.parent.name for p in dataset.glob("videos/*/meta.json"))
    out.mkdir(parents=True, exist_ok=True)
    model = json.loads((templates / "manifest.json").read_text(encoding="utf-8")).get("model_name", "?")
    sp = {"queries": queries, "offset": post_offset, "post": post_frames, "window": history_window, "parts": parts, "per_part": per_part,
          "direction": direction}
    inverse = direction == "history_query"
    variants = VARIANTS + (distance_variants(lambdas) if distance_factor else ())
    lam_arg = lambdas if distance_factor else None
    sweep_variants = (HEAD,) + tuple(fused_name(l) for l in lambdas if distance_factor)
    types = (*EVENT_TYPES, "both")
    agg: dict = {}
    thr = {v: {ty: array("d") for ty in types} for v in sweep_variants}                      # 5 numbers per scored crop query (see sweep)
    new_vehicle = {v: {ty: [] for ty in types} for v in sweep_variants}                      # top-1 scores of the unscored own_absent queries with a GT
    unscored = {ty: {"no_gt": 0, "no_correct_track": 0, "new_vehicle": 0, "no_correct_other": 0, "total": 0} for ty in types}
    unique = {ty: set() for ty in types}
    track_level = {ty: {"n": 0, "scored": 0, "own_correct": 0, "top1_correct": 0, "corrected": 0, "harmed": 0} for ty in types}
    kp = KpStats()
    pp_rows: List[dict] = []                                                                 # the per_problem.csv rows (track-level queries), in memory
    videos, status, no_problems, done = [], [], [], []
    ev_probs: List[dict] = []
    skipped = [v for v in ids if v not in tpl_files]
    fq = open(out / "per_query.csv", "w", encoding="utf-8", newline="")
    fp = open(out / "per_problem.csv", "w", encoding="utf-8", newline="")
    fg = open(out / "gallery.csv", "w", encoding="utf-8", newline="")
    wq, wp = csv.DictWriter(fq, fieldnames=row_head(variants), restval=""), csv.DictWriter(fp, fieldnames=problem_head(variants), restval="")
    wg = csv.DictWriter(fg, fieldnames=GALLERY_HEAD, restval="")
    wq.writeheader()
    wp.writeheader()
    wg.writeheader()
    for vid in (v for v in ids if v in tpl_files):
        split_name, tfile = tpl_files[vid]
        probs = swap_switch_problems(dataset, vid)
        if not probs:
            no_problems.append(vid)
            continue
        ev_probs += probs
        t0 = time.time()
        ctx = load_ctx(dataset, vid, tfile, f"{split_name}/{vid}")
        fps, fps_source = ctx["fps"], ctx["fps_source"]
        kp.add_crops(list(ctx["crops"].values()))
        speed = own_speed(ctx["crops"], fps)
        warn = speed["median_speed_mps"] is not None and speed["median_speed_mps"] > gate_speed
        n_vid_queries = 0
        for p in probs:
            ty = p["type"]
            S = problem_setup(ctx, p, sp)
            T, inv, tracks = S.T, S.inv, S.tracks
            st = {"video_id": vid, "set": split_name, "problem_id": p["problem_id"], "type": ty, "frame": T, "hypo_ids": inv,
                  "n_gallery_tracks": len(tracks), "n_queries": 0, "n_scored": 0, "n_track_queries": 0, "reason": ""}
            status.append(st)
            if not tracks:
                st["reason"] = S.why_no_gallery
                continue
            if not S.queries:
                st["reason"] = S.why_no_query
                continue
            for t in tracks:
                wg.writerow({**gallery_row(t, vid, split_name, p, T, inv), "anchor_crop_uid": (t.first if inverse else t.last).crop_uid})
            gal = Gallery(tracks, ctx["U"], **S.gallery_kw)

            def evaluate_q(q: RQ) -> dict:
                c = q.crop
                res = evaluate(gal, q.qu, c.identity, c.hypo, c.frame, c.position, fps, gate_m, gate_speed, c.bbox, lam_arg, dist_scale_px, q.qcrops)
                res["clean"] = res["clean"] and not (q.track is not None and q.track.mixed)       # history_query: a mixed query track is not clean either
                return res

            def track_level_row(q: RQ, res: dict) -> None:
                c, own = q.crop, res["own"]
                row = problem_row(res, tracks, variants, video=vid, set=split_name, problem_id=p["problem_id"], type=ty, T=T, hypo=c.hypo,
                                  n_post_crops=(0 if own is None else len(tracks[own].crops)) if inverse else len(q.qcrops),
                                  n_query_crops=len(q.qcrops), gt=c.identity)
                wp.writerow(row)
                pp_rows.append(row)
                st["n_track_queries"] += 1
                for key in (ty, "both"):
                    tl = track_level[key]
                    tl["n"] += 1
                    tl["scored"] += res["scored"]
                    tl["own_correct"] += res["scored"] and res["status"] == "own_correct"
                    tl["top1_correct"] += res["scored"] and res[(HEAD, "none")]["top1_correct"]
                    tl["corrected"] += row["verdict"] == "CORRECTED"
                    tl["harmed"] += row["verdict"] == "HARMED"

            for q in S.queries:
                res = evaluate_q(q)
                c, k = q.crop, q.offset
                add_counts(agg, (split_name, vid, ty, k), res)
                if res["clean"]:
                    add_counts(agg, (split_name, vid, ty, k), res, "clean")
                for key in (ty, "both"):
                    unique[key].add(q.crop_uid)
                row = query_row(res, tracks, c, q.track)
                wq.writerow({"video": vid, "set": split_name, "problem_id": p["problem_id"], "type": ty, "T": T, "hypo": c.hypo, "frame": c.frame,
                             "offset": k, **row})
                kp.add_query(res, row, split_name, ty, tracks)
                st["n_queries"] += 1
                st["n_scored"] += res["scored"]
                for v in sweep_variants:
                    h, sv = res[(v, "none")], res["scores"][v]
                    if res["scored"]:
                        item = (float(sv[h["top"]]), -np.inf if res["own"] is None else float(sv[res["own"]]), float(h["top"] == res["own"]),
                                float(h["top1_correct"]), STATUSES.index(res["status"]))
                        for key in (ty, "both"):
                            thr[v][key].extend(item)
                    elif c.identity is not None and res["status"] == "own_absent":
                        for key in (ty, "both"):
                            new_vehicle[v][key].append(float(sv[h["top"]]))
                if not res["scored"]:
                    for key in (ty, "both"):
                        u = unscored[key]
                        u["total"] += 1
                        if c.identity is None:
                            u["no_gt"] += 1
                            continue
                        u["no_correct_track"] += 1
                        u["new_vehicle" if res["status"] == "own_absent" else "no_correct_other"] += 1
                if inverse and c.hypo in inv:                                        # history_query: the involved queries are the track-level queries
                    track_level_row(q, res)
            n_vid_queries += st["n_queries"]
            for q in S.track_queries:
                track_level_row(q, evaluate_q(q))
            if not st["n_track_queries"]:       # `--post-queries all`: only non-involved hypotheses have queries; the crop-level tables keep them
                st["reason"] = "no track-level query: no " + ("history track" if inverse else "post-event crop") + " of the involved hypotheses"
        secs = round(time.time() - t0, 2)
        scored = int(agg_sum(agg, video=vid, variant=HEAD, gate="none")[1])
        print(f"[recovery] {vid} ({split_name}): {len(probs)} problems, {n_vid_queries} queries, {scored} scored, {secs} s", file=sys.stderr, flush=True)
        if warn:
            print(f"[recovery] WARNING {vid}: median own-track speed {speed['median_speed_mps']:.1f} m/s > gate speed {gate_speed:g} m/s "
                  f"(fps {fps:g}, {fps_source}): the gate is tighter than the vehicles move; check the video fps", file=sys.stderr, flush=True)
        videos.append({"video_id": vid, "set": split_name, "seconds": secs, "fps": fps, "fps_source": fps_source, **speed, "speed_warning": bool(warn),
                       "n_problems": len(probs), "n_queries": n_vid_queries})
        done.append((vid, split_name, tfile, probs))
        del ctx
    fq.close()
    fp.close()
    fg.close()
    for v in videos:
        v["both"] = metrics_of(agg_sum(agg, video=v["video_id"], variant=HEAD, gate="none"))
        v["by_type"] = {ty: metrics_of(agg_sum(agg, video=v["video_id"], type=ty, variant=HEAD, gate="none")) for ty in EVENT_TYPES}
    choice = choose_lambda(agg, lambdas) if distance_factor else None
    if choice:   # fused(lambda*) on the held-out videos and, labelled in-sample, on all videos
        choice.update({w: metrics_of(agg_sum(agg, variant=fused_name(choice["lambda"]), gate="none", **where))
                       for w, where in (("test", {"set": "test"}), ("all", {}))})
    lam = choice["lambda"] if choice else None
    # the sheets need lambda*, which is known only now: a second pass over the videos writes them
    sheet_info: Dict[str, dict] = {}
    n_sheets = n_dropped = 0
    if sheets:
        vindex = video_index(Path(videos_dir).resolve()) if videos_dir else None
        for vid, split_name, tfile, probs in done:
            ctx = load_ctx(dataset, vid, tfile, f"{split_name}/{vid}")
            jobs = [j for j in (sheet_job(ctx, p, sp, gate_m, gate_speed, sheet_queries, lam_arg, dist_scale_px, lam) for p in probs) if j]
            try:
                sh = recovery_sheets.write_video_sheets(
                    out, vid, jobs, model=model, params=sp, videos_dir=Path(videos_dir).resolve() if videos_dir else None,
                    annotation_dir=Path(annotation_dir).resolve() if annotation_dir else None, vindex=vindex,
                    budget=None if max_sheets is None else max_sheets - n_sheets)
                n_sheets += sh["n"]
                n_dropped += sh["dropped"]
                sheet_info[vid] = {"n": sh["n"], "dropped": sh["dropped"], "note": sh["note"], "problems": [e["problem_id"] for e in sh["entries"]]}
            except SHEET_ERRORS as e:
                sheet_info[vid] = {"n": 0, "dropped": 0, "note": "", "problems": [], "error": str(e)}
                print(f"[recovery] WARNING {vid}: sheets not written: {e}", file=sys.stderr, flush=True)
            del ctx
    tags = {"reid": HEAD, **({"fused": fused_name(lam)} if distance_factor else {})}
    outcomes = {tag: correctability.problem_outcome_rows(pp_rows, v) for tag, v in tags.items()}
    sheet_of = {(vid, pid): f"sheets/{vid}/{pid}.jpg" for vid, x in sheet_info.items() for pid in x.get("problems", ())}
    res = {"direction": direction, "videos": videos, "videos_evaluated": [v["video_id"] for v in videos], "videos_skipped": skipped,
           "videos_no_problems": no_problems, "event_check_line": event_check.no_change_line(ev_probs),
           "per_set_videos": {s: sum(v["set"] == s for v in videos) for s in {v["set"] for v in videos}}, "problem_status": status,
           "variants": list(variants), "lambda_choice": choice,
           "threshold": {ty: sweep(np.frombuffer(thr[HEAD][ty]), new_scores=new_vehicle[HEAD][ty]) for ty in types}, "track_level": track_level,
           "unscored": unscored, "unique_queries": {ty: len(u) for ty, u in unique.items()},
           "accuracy": {tag: correctability.accuracy_summary(rows) for tag, rows in outcomes.items()},
           "problems_skipped": sum(bool(s["reason"]) for s in status), "keypoints": kp_summary(kp),
           "sheets": {"enabled": sheets, "off_reason": "`--no-sheets`", "dir": "sheets", "n": n_sheets, "dropped": n_dropped, "videos": sheet_info,
                      "n_problems": sum(len(d[3]) for d in done) if sheets else 0,
                      "skip_text": "no history track of the involved hypotheses or no post-event crop" if inverse
                      else "no gallery track (no history crop in the window) or no post-event crop"},
           "summary": {ty: {v: {g: metrics_of(agg_sum(agg, type=None if ty == "both" else ty, variant=v, gate=g)) for g in GATES} for v in variants}
                       for ty in types},
           "test_head": metrics_of(agg_sum(agg, set="test", variant=HEAD, gate="none")),       # both types, held-out videos (the comparison of the directions)
           "by_offset": {ty: [metrics_of(agg_sum(agg, type=None if ty == "both" else ty, offset=k, variant=HEAD, gate="none"))
                              for k in range(post_frames)] for ty in types},
           "_agg": agg, "_kp": kp, "_outcomes": outcomes, "_sheet_of": sheet_of}
    if make_correctability and correctability.pd is None:   # cfg records what is done, so a rerun with pandas is not "the same options"
        print(f"[recovery] WARNING: {correctability.MISSING_PANDAS}; correctability/ is skipped", file=sys.stderr, flush=True)
        make_correctability = False
        res["correctability_skipped"] = correctability.MISSING_PANDAS
    if distance_factor:
        fv = fused_name(lam)
        res["threshold_fused"] = {ty: sweep(np.frombuffer(thr[fv][ty]), fused_grid(np.frombuffer(thr[fv][ty])), new_vehicle[fv][ty]) for ty in types}
    cfg = {"direction": direction, "post_frames": post_frames, "post_offset": post_offset, "history_window": history_window, "parts": parts,
           "per_part": per_part, "queries": queries, "gate_m": gate_m, "gate_speed_mps": gate_speed, "sheets": sheets, "sheet_queries": sheet_queries,
           "max_sheets": max_sheets, "plots": make_plots, "lambdas": list(lambdas), "dist_scale_px": dist_scale_px, "distance_factor": distance_factor,
           "correctability": make_correctability, "dataset": str(dataset.resolve()), "templates": str(templates.resolve()),
           "manifest_sha256": sha256_file(templates / "manifest.json"), "meta_sha256": meta_digest(dataset),
           "n_videos_evaluated": len(videos), "n_videos_skipped": len(skipped), "n_videos_no_problems": len(no_problems)}
    write_csvs(out, res, cfg)
    write_problem_outcomes(out, res)
    corr = correctability.build(out, dataset, HEAD, fused_name(lam) if distance_factor else None, make_plots and bool(videos), direction) \
        if make_correctability and videos else None
    res["correctability"] = corr and corr["summary"]
    write_report(out, res, cfg, corr["lines"] if corr else [f"Correctability not written: {res['correctability_skipped']}."]
                 if "correctability_skipped" in res else ())
    if make_plots and videos:
        plots(out, res, cfg)
    (out / "metrics.json").write_text(json.dumps(clean(res), indent=2, default=float), encoding="utf-8")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return clean(res)


def track_columns(res: dict, variants: Sequence[str]) -> dict:
    out = {}
    for v in variants:
        out[f"top1_correct_{v}"] = int(res[(v, "none")]["top1_correct"]) if res["scored"] else None
        out[f"rank_{v}"] = res[(v, "none")]["rank"]
    return out


def problem_row(res: dict, tracks: List[Track], variants: Sequence[str], **base) -> dict:
    """The per_problem.csv row of a track-level query (base = video, set, problem_id, type, T, hypo, n_post_crops, n_query_crops, gt)."""
    r = res[(HEAD, "none")]
    top, own = tracks[r["top"]], res["own"]
    return {**base, "scored": int(res["scored"]), "no_candidate_reason": res["reason"], "own_status": res["status"],
            "own_rank": None if own is None else int(np.nonzero(r["order"] == own)[0][0]) + 1, "own_score": at(res["scores"][HEAD], own),
            "top1_hypo": top.hypo, "top1_identity": top.identity, "top1_correct": int(r["top1_correct"]) if res["scored"] else None,
            "rank_first_correct": r["rank"], "verdict": verdict(res), "n_gallery_tracks": len(tracks), **locate(res, tracks),
            **track_columns(res, variants)}


def nvis_text(q: RQ) -> str:
    """The sheet text for the visible keypoints of a query: one number (crop) or per part of the sampled crops (history track)."""
    nv = lambda c: "-" if c.n_visible is None else str(c.n_visible)
    if q.track is None:
        return f"n_vis {nv(q.crop)}"
    return "n_vis " + " ".join(f"{recovery_sheets.part_letters(len(q.track.parts), i)}:" + ",".join(nv(c) for c in part) for i, part in enumerate(q.track.parts))


def sheet_job(ctx: dict, p: dict, sp: dict, gate_m: float, gate_speed: float, n_rows: int, lam_arg, scale: float, lam: Optional[float]) -> Optional[dict]:
    """The sheet data of one problem (None: nothing to show). post_query: up to n_rows post crops per involved hypothesis; history_query: the history
    track of every involved hypothesis; counts over all queries of the involved hypotheses."""
    S = problem_setup(ctx, p, sp)
    if not S.tracks or not S.queries:
        return None
    inverse = sp["direction"] == "history_query"
    gal, fps = Gallery(S.tracks, ctx["U"], **S.gallery_kw), ctx["fps"]
    ev = lambda q: evaluate(gal, q.qu, q.crop.identity, q.crop.hypo, q.frame, q.crop.position, fps, gate_m, gate_speed, q.crop.bbox, lam_arg, scale, q.qcrops)
    blocks, stats = [], {"n_queries": 0, "n_scored": 0, "own_correct": 0, "top1_correct": 0, "corrected": 0, "harmed": 0}
    for h in S.inv:
        qs = [q for q in S.queries if q.crop.hypo == h]
        rows = []
        for q in (qs if inverse else pick_queries(qs, n_rows)):
            res, c = ev(q), q.crop
            r = res[(HEAD, "none")]
            row = {"crop": c, "offset": q.offset, "gt": c.identity, "status": res["status"], "scored": res["scored"],
                   "why": res["reason"], "top1": r["top"], "top1_correct": r["top1_correct"], "rank": r["rank"], "verdict": verdict(res),
                   "scores": res["scores"], "correct": res["correct"], "own": res["own"], "kp": res.get("kp"), "n_vis_text": nvis_text(q)}
            if inverse:
                t = q.track
                row["head"] = [f"h={c.hypo} GT={'-' if c.identity is None else c.identity} ({round(100 * t.purity)}%)",
                               f"history f{t.first_frame}-f{t.last_frame}", f"sampled {t.sampled_frames}"]
            if lam is not None:
                f = res[(fused_name(lam), "none")]
                row.update({"d_px": res["d_px"], "gap": res["gap"], "fused_top1": f["top"], "fused_correct": f["top1_correct"], "fused_verdict": verdict(res, fused_name(lam))})
            rows.append(row)
        for q in qs:
            res = ev(q)
            stats["n_queries"] += 1
            stats["n_scored"] += res["scored"]
            stats["own_correct"] += res["scored"] and res["status"] == "own_correct"
            stats["top1_correct"] += res["scored"] and res[(HEAD, "none")]["top1_correct"]
            stats["corrected"] += verdict(res) == "CORRECTED"
            stats["harmed"] += verdict(res) == "HARMED"
        title = f"h={h} (prediction id)" + (" history track" if inverse else "")
        blocks.append({"hypo": h, "title": title + ("" if qs else f"   no crop at frames {S.f0}..{S.f1}" if not inverse else f"   no history crop in T-{sp['window']}..T-1"),
                       "rows": rows})
    return {"prob": p, "tracks": S.tracks, "blocks": blocks, "ctx_frame": S.f0, "ctx_crops": ctx["by_frame"].get(S.f0, []), "stats": stats}


# ---------------------------------------------------------------- keypoints and problem outcomes

KP_RATE_BINS = ((0.0, 0.25, "<25 %"), (0.25, 0.5, "25-50 %"), (0.5, 0.75, "50-75 %"), (0.75, float("inf"), ">=75 %"))


def kp_rate_bin(x: Optional[float]) -> str:
    return "unknown" if x is None else next(name for lo, hi, name in KP_RATE_BINS if lo <= x < hi)


def mean_n(xs: Sequence[float]) -> dict:
    return {"n": len(xs), "mean": float(np.mean(xs)) if len(xs) else None}


def kp_summary(kp: KpStats) -> dict:
    """Keypoint diagnostics (docs/FULL_EVAL.md 4d.2) from the records of the scored queries (headline variant, no gate): crops and pairs without
    keypoints, kp_rate of same / different vehicle pairs and its AUC, and per bin of kp_rate_correct / min(n_vis) the top-1 accuracy, corrected, harmed."""
    same, diff = np.frombuffer(kp.same, np.float32), np.frombuffer(kp.diff, np.float32)
    auc = exact_auc(same, diff)

    def by(key) -> dict:
        out = {}
        for rec in kp.records:
            b = out.setdefault(key(rec), {"n_scored": 0, "top1_correct": 0, "own_correct": 0, "corrected": 0, "harmed": 0})
            _, _, status, ok, *_ = rec
            b["n_scored"] += 1
            b["top1_correct"] += ok
            b["own_correct"] += status == "own_correct"
            b["corrected"] += status != "own_correct" and ok
            b["harmed"] += status == "own_correct" and not ok
        return out
    top1 = lambda ok: [r[6] for r in kp.records if r[3] == ok and r[6] is not None]
    return {"crops": kp.crops, "crops_no_keypoints": kp.crops_no_kp, "pairs": kp.pairs, "pairs_no_keypoints": kp.pairs_no_kp,
            "same_vehicle": mean_n(same), "different_vehicle": mean_n(diff), "auc": None if np.isnan(auc) else float(auc),
            "by_kp_rate_correct": by(lambda r: kp_rate_bin(r[4])), "by_min_n_vis": by(lambda r: kp_bin(None if r[5] is None else int(r[5]))),
            "kp_rate_top1_correct": mean_n(top1(True)), "kp_rate_top1_wrong": mean_n(top1(False)), "n_records": len(kp.records)}


def write_problem_outcomes(out: Path, res: dict) -> None:
    """problem_outcomes.csv: one row per (variant, problem): outcome, reason, and the sheet (path relative to `out`, empty = none written)."""
    csv_write(out / "problem_outcomes.csv", [{"variant": tag, **r, "sheet": res["_sheet_of"].get((r["video"], r["problem_id"]), "")}
                                             for tag, rows in res["_outcomes"].items() for r in rows])


def acc_text(a: dict) -> str:
    return (f"n={a['problems']} fully_corrected={a['fully correctable']} partly_corrected={a['partly correctable']} not_corrected={a['not correctable']} "
            f"harmed={a['harmed']} no_tracker_error={a['no tracker error']} no_candidate={a['no candidate']} upper_bound={pct(a['upper_bound'])} "
            f"achieved={pct(a['achieved'])} (of {a['with_tracker_error']} with a tracker error and a candidate; incl. partly {pct(a['achieved_incl_partly'])})")


def headline(r: dict) -> str:
    """Accuracy of the correction per problem (all and test videos, per type), then tracker accuracy (overall, linked tracks, own status counts), re-ID
    top-1, corrected, harmed, false links, nets and n (both types, mean, no gate); then lambda* with the fused numbers on the test videos (and on all
    videos, labelled in-sample for lambda*) and the outcome counts of the correctability analysis when they exist. Both directions: one block each."""
    if r["direction"] == "both":
        return "\n".join(f"== {d} ==\n{headline(r[d])}" for d in DIRECTIONS)
    acc = r["accuracy"]["reid"]
    out = (f"[{r['direction']}] problems, all videos: {acc_text(acc['all']['both'])}\n"
           f"problems, test videos: {acc_text(acc['test']['both'])}\n"
           + "".join(f"problems, all videos, {ty}: {acc_text(acc['all'][ty])}\n" for ty in EVENT_TYPES))
    if "fused" in r["accuracy"]:
        f = r["accuracy"]["fused"]
        out += f"problems, fused lambda*={r['lambda_choice']['lambda']:g}, test videos: {acc_text(f['test']['both'])}\n"
    m = r["summary"]["both"][HEAD]["none"]
    t0 = r["threshold"]["both"][0]
    out += (f"tracker_acc={f4(m['tracker_acc'])} tracker_acc_linked={f4(m['tracker_acc_linked'])} "
            f"own_correct/wrong/absent={m['own_correct']}/{m['own_wrong']}/{m['own_absent']} reid_top1={f4(m['top1'])} corrected={m['corrected']} "
            f"harmed={m['harmed']} false_link={t0['false_link']} net={m['net']:+d} net_with_false_links={t0['net_with_false_links']:+d} "
            f"n_scored={m['n_scored']} (queries {m['n_queries']})")
    if r.get("lambda_choice"):
        lc = r["lambda_choice"]
        fmt = lambda m: f"top1={f4(m['top1'])} corrected={m['corrected']} harmed={m['harmed']} net={m['net']:+d} (n_scored={m['n_scored']})"
        out += (f"\nlambda*={lc['lambda']:g} (chosen on {lc['basis']}) fused, test videos: "
                + (fmt(lc["test"]) if lc["test"]["n_scored"] else "no scored test query") + f"; all videos, in-sample for lambda*: {fmt(lc['all'])}")
    if r.get("correctability"):
        c = r["correctability"]["reid"]
        out += ("\noutcomes (reid): corrected={corrected} harmed={harmed} not_corrected={not_corrected} no_candidate={no_candidate} both_right={both_right}"
                .format(**c))
    return out


# ---------------------------------------------------------------- both directions

def comparison_rows(res: dict, tag: str = "reid") -> List[list]:
    rows = []
    for d in DIRECTIONS:
        r = res[d]
        ms = {"all": r["summary"]["both"][HEAD if tag == "reid" else fused_name(r["lambda_choice"]["lambda"])]["none"],
              "test": r["test_head"] if tag == "reid" else r["lambda_choice"]["test"]}
        for scope in ("test", "all"):
            a, m = r["accuracy"][tag][scope]["both"], ms[scope]
            rows.append([d, scope, a["problems"], a["fully correctable"], a["partly correctable"], a["not correctable"], a["harmed"], a["no tracker error"],
                         a["no candidate"], pct(a["upper_bound"]), pct(a["achieved"]), pct(a["achieved_incl_partly"]), m["n_scored"],
                         rate(m["top1"], m["n_scored"]), m["corrected"], m["harmed"]])
    return rows


def write_both_report(out: Path, res: dict, cfg: dict) -> None:
    cols = ["direction", "videos", "problems", "fully corrected", "partly", "not corrected", "harmed", "no tracker error", "no candidate", "upper bound",
            "achieved", "achieved incl. partly", "scored queries", "re-ID top-1", "corrected", "harmed"]
    L = ["# Recovery evaluation: both directions", "",
         f"Dataset: `{cfg['dataset']}`. Templates: `{cfg['templates']}`. `post_query` (post-event crops are the queries, the history tracks the gallery) and "
         "`history_query` (the history tracks are the queries, the post-event tracks the gallery) with the same options; each direction has its own folder "
         "with the full report, CSVs, plots, correctability and sheets:", ""]
    L += [f"- [`{d}/report.md`]({d}/report.md)" for d in DIRECTIONS]
    L += ["", "## Accuracy of the correction: both directions (cosine re-ID, variant `mean`)", "",
          "Problem columns: see the section Accuracy of the correction of each report (`achieved` = fully corrected problems / problems with a tracker error and a "
          "candidate). The two problem sets differ between the directions: a problem has a candidate when its identity is in the gallery of that direction. "
          "Query columns: scored queries are crops (post_query) or tracks (history_query), so their n are not comparable. No parameter is tuned for "
          "the cosine variant, so `all` is not in-sample.", ""]
    L += table(cols, comparison_rows(res)) + [""]
    if all("fused" in res[d]["accuracy"] for d in DIRECTIONS):
        L += ["## Fused (lambda* chosen per direction on its validation videos)", "", "`test` rows are held out; the `all` rows are in-sample for lambda*. "
              + "; ".join(f"{d}: lambda*={res[d]['lambda_choice']['lambda']:g}" for d in DIRECTIONS), ""]
        L += table(cols, comparison_rows(res, "fused")) + [""]
    sh = {d: res[d]["sheets"] for d in DIRECTIONS}
    L += ["## Sheets", ""] + [f"- {d}: " + (no_sheets_line(x) or f"{x['n']} sheets in `{d}/sheets/`") for d, x in sh.items()] + [""]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")


def run(dataset: Path, templates: Path, out: Path, *args, direction: str = "post_query", **kw) -> dict:
    """One direction (`post_query` default, `history_query`) into `out`, or `both`: each into out/<direction>/ plus a comparison report.md in `out`.
    The other arguments are those of `run_direction`."""
    if direction != "both":
        return run_direction(dataset, templates, out, *args, direction=direction, **kw)
    dataset, templates, out = Path(dataset), Path(templates), Path(out)
    check_out_dir(out)
    if (out / "report.md").exists():
        raise SystemExit(f"{out / 'report.md'} exists; give a new --out (nothing is overwritten)")
    res = {d: run_direction(dataset, templates, out / d, *args, direction=d, **kw) for d in DIRECTIONS}
    cfg = {**yaml.safe_load((out / DIRECTIONS[0] / "config.yaml").read_text(encoding="utf-8")), "direction": "both"}
    write_both_report(out, res, cfg)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({d: {k: res[d][k] for k in ("accuracy", "keypoints", "lambda_choice")} for d in DIRECTIONS}, indent=2, default=float),
                                      encoding="utf-8")
    sheets = [res[d]["sheets"] for d in DIRECTIONS]
    return {"direction": "both", **res, "sheets": {**sheets[0], "n": sum(x["n"] for x in sheets), "dropped": sum(x["dropped"] for x in sheets),
                                                   "n_problems": sum(x["n_problems"] for x in sheets),
                                                   "videos": {f"{d}/{v}": x for d in DIRECTIONS for v, x in res[d]["sheets"]["videos"].items()}}}


def positive_int(x: str) -> int:
    v = int(x)
    if v < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="problem_extractor.recovery_eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, type=Path, help="<out_dir>/track_set")
    ap.add_argument("--templates", required=True, type=Path, help="<work>/templates/<model>__<preproc>")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--direction", choices=[*DIRECTIONS, "both"], default="post_query",
                    help="post_query: post-event crops are the queries, the history tracks the gallery (default); history_query: the history tracks are the "
                         "queries, the post-event tracks the gallery; both: each into <out>/<direction>/ and a comparison report.md in <out>")
    ap.add_argument("--post-frames", type=positive_int, default=10, help="number of frames after the event (post_query: the queries, history_query: the gallery)")
    ap.add_argument("--post-offset", type=int, default=0, help="first query frame = T + offset")
    ap.add_argument("--history-window", type=positive_int, default=60, help="history = frames T-window .. T-1")
    ap.add_argument("--parts", type=positive_int, default=3, help="contiguous groups of a track's history (3 = start / mid / end)")
    ap.add_argument("--per-part", type=positive_int, default=2, help="sampled crops per group")
    ap.add_argument("--post-queries", choices=["involved", "all"], default="involved")
    ap.add_argument("--gate-m", type=float, default=3.0)
    ap.add_argument("--gate-speed-mps", type=float, default=40.0)
    ap.add_argument("--lambdas", type=float, nargs="+", default=list(DEFAULT_LAMBDAS),
                    help="distance factor: fused score = cosine - lambda * d_px / scale; lambda = 0 is the cosine variant")
    ap.add_argument("--dist-scale-px", type=float, default=DIST_SCALE_PX, help="distance factor: pixels that cost 1.0 of cosine at lambda = 1")
    ap.add_argument("--no-distance-factor", action="store_true", help="skip the variants dist / fused")
    ap.add_argument("--no-correctability", action="store_true", help="skip correctability/ (statistics, plots, example montages)")
    ap.add_argument("--videos-dir", type=Path, default=None, help="sheets: folder of the videos (context panel)")
    ap.add_argument("--annotation-dir", type=Path, default=None, help="sheets: folder of <video>.xml")
    ap.add_argument("--sheet-queries", type=positive_int, default=6, help="sheets (post_query): post-event crops per involved hypothesis")
    ap.add_argument("--no-sheets", action="store_true")
    ap.add_argument("--max-sheets", type=positive_int, default=None)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    if (a.videos_dir is None) != (a.annotation_dir is None) and not a.no_sheets:
        print("WARNING: the context panel of the sheets needs both --videos-dir and --annotation-dir; the sheets get no panel", file=sys.stderr)
    r = run(a.dataset, a.templates, a.out, a.post_frames, a.post_offset, a.history_window, a.parts, a.per_part, a.post_queries, a.gate_m,
            a.gate_speed_mps, not a.no_plots, not a.no_sheets, a.sheet_queries, a.max_sheets, a.videos_dir, a.annotation_dir,
            a.lambdas, a.dist_scale_px, not a.no_distance_factor, not a.no_correctability, direction=a.direction)
    for d, x in ({d: r[d]["sheets"] for d in DIRECTIONS} if a.direction == "both" else {None: r["sheets"]}).items():   # both: one line per direction
        tag, where = (f"[{d}] ", a.out / d / "sheets") if d else ("", a.out / "sheets")
        print(tag + (no_sheets_line(x) or f"sheets: {x['n']} in {where}"))
    print(f"{headline(r)} out={a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
