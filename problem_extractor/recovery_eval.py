"""Recovery (post-event re-link) evaluation from kit templates (docs/FULL_EVAL.md section 4c).

  python -m problem_extractor.recovery_eval --dataset <out_dir>/track_set --templates <work>/templates/<model>__<preproc> --out <dir>
      [--post-frames 10] [--post-offset 0] [--history-window 60] [--parts 3] [--per-part 2] [--post-queries involved|all]
      [--gate-m 3] [--gate-speed-mps 40] [--videos-dir D --annotation-dir A] [--sheet-queries 6] [--no-sheets] [--max-sheets N]

After a swap / switch at frame T the crops of the frames T+offset .. T+offset+post-1 (queries: the involved hypotheses, or all) are
matched against the history tracks of T-window..T-1, each represented by sampled crops (start / mid / end parts); the re-ID decision
(top-1 track) is compared with the tracker's own assignment (the query's own hypothesis): tracker accuracy, re-ID accuracy,
CORRECTED (tracker wrong or absent, re-ID right), HARMED (tracker right, re-ID wrong), plus a threshold sweep. Counters are additive
per (set, video, type, offset, variant, gate), so every table is a sum over keys.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from .event_eval import DEFAULT_FPS, EVENT_TYPES, Crop, clean, load_video, query_identity, table
from . import recovery_sheets
from .inputs import video_index
from .lag_sheets import pick_queries
from .pipeline import check_out_dir
from .reid_problem import meta_digest, pct
from .temporal_eval import own_speed
from reid_eval.common import sha256_file  # noqa: E402
from reid_eval.templates import SETS  # noqa: E402

VARIANTS = ("mean", "max", "start", "mid", "end")
HEAD = "mean"
GATES = ("none", "dist")
STATUSES = ("own_correct", "own_wrong", "own_absent")
KEYS = ("set", "video", "type", "offset", "variant", "gate", "subset")
SUBSETS = ("all", "clean")
MIXED_PURITY = 0.6           # a gallery track whose window purity is below this is `mixed`
NK = 12                      # counters: queries, scored, top1, top3, rank sum, n ranked, 6 cells (status x top-1 correct / wrong)
THRESHOLDS = (None,) + tuple(round(0.05 * i, 2) for i in range(21))
REPORT_THRESHOLDS = (None, 0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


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
    mixed: bool                       # purity < MIXED_PURITY
    last: Crop                        # the last crop of the window

    @property
    def n_per_part(self) -> List[int]:
        return [len(p) for p in self.parts]


def label_share(crops: Sequence[Crop], ident: Optional[str]) -> float:
    lab = [c.identity for c in crops if c.identity is not None]
    return sum(i == ident for i in lab) / len(lab) if lab and ident is not None else 0.0


def sample_parts(crops: Sequence[Crop], n_parts: int, per_part: int) -> List[List[Crop]]:
    """Window crops by frame -> `n_parts` contiguous groups of (nearly) equal count, `per_part` evenly spaced crops from each (one crop:
    the middle one); fewer crops than n_parts * per_part: all crops (same groups); fewer crops than n_parts: one part per crop."""
    cs = sorted(crops, key=lambda c: (c.frame, c.crop_uid))
    n = len(cs)
    groups = [[cs[i]] for i in range(n)] if n < n_parts else [[cs[i] for i in idx] for idx in np.array_split(np.arange(n), n_parts)]
    if n < n_parts * per_part:
        return groups
    out = []
    for g in groups:
        pick = [len(g) // 2] if per_part == 1 else np.linspace(0, len(g) - 1, per_part).round().astype(int)
        out.append([g[i] for i in pick])
    return out


def build_tracks(by_frame: Dict[int, List[Crop]], T: int, window: int, n_parts: int, per_part: int) -> List[Track]:
    """The gallery of a problem: every hypothesis with a crop in T-window..T-1 (by_frame: frame -> crops sorted by crop_uid, built once per video)."""
    win: Dict[int, List[Crop]] = {}
    for f in range(T - window, T):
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
                            ident is not None and purity < MIXED_PURITY, cs[-1]))
    return tracks


def part_index(variant: str, n_parts: int) -> int:
    return {"start": 0, "mid": n_parts // 2, "end": n_parts - 1}[variant]


class Gallery:
    """The history tracks of one problem with their score matrices (unit vectors)."""

    def __init__(self, tracks: List[Track], U: Dict[str, np.ndarray]):
        self.tracks = tracks
        self.index = {t.hypo: i for i, t in enumerate(tracks)}
        self.units = [np.stack([U[c.crop_uid] for p in t.parts for c in p]) for t in tracks]
        self.mean = np.stack([unit(u.mean(0)) for u in self.units]) if tracks else np.zeros((0, 1), np.float32)
        self.pv = {v: np.stack([unit(np.mean([U[c.crop_uid] for c in t.parts[part_index(v, len(t.parts))]], 0)) for t in tracks])
                   if tracks else np.zeros((0, 1), np.float32) for v in ("start", "mid", "end")}

    def scores(self, qu: np.ndarray) -> Dict[str, np.ndarray]:
        out = {"mean": self.mean @ qu, "max": np.array([float((u @ qu).max()) for u in self.units], np.float32)}
        out.update({v: m @ qu for v, m in self.pv.items()})
        return out


def evaluate(gal: Gallery, qu: np.ndarray, gt: Optional[str], hypo: int, frame: int, pos, fps: float, gate_m: float,
             gate_speed: float) -> dict:
    """Scores, correctness, tracker status and, per (variant, gate), the top-1 track, its correctness and the rank of the first
    correct track. Ranking: descending score, ties to the lowest hypothesis id (the gallery order); the gate removes candidates."""
    tracks = gal.tracks
    nt = len(tracks)
    sc = gal.scores(qu)
    correct = np.array([gt is not None and t.identity is not None and t.identity == gt for t in tracks], bool)
    own = gal.index.get(hypo)
    status = "own_absent" if own is None else "own_correct" if correct[own] else "own_wrong"
    allowed = {"none": np.ones(nt, bool), "dist": np.ones(nt, bool)}
    if pos is not None:
        for i, t in enumerate(tracks):
            lp = t.last.position
            if lp is not None:
                d = float(np.hypot(pos[0] - lp[0], pos[1] - lp[1]))
                allowed["dist"][i] = d <= gate_m + gate_speed * (frame - t.last.frame) / fps
    res = {"scores": sc, "correct": correct, "own": own, "status": status, "scored": bool(gt is not None and correct.any()),
           "clean": not (gt is not None and any(t.mixed and gt in t.tied for t in tracks))}   # clean: no mixed track has this GT among its majority
    for v in VARIANTS:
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
    for v in VARIANTS:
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

ROW_HEAD = (["video", "set", "problem_id", "type", "T", "hypo", "frame", "offset", "query_gt", "scored", "own_status", "own_rank", "own_score",
             "top1_hypo", "top1_identity", "top1_purity", "top1_sampled_purity", "top1_mixed", "top1_score", "top1_correct", "rank_first_correct",
             "top1_correct_dist", "rank_first_correct_dist", "verdict", "clean"]
            + [f"{c}_{v}" for v in VARIANTS for c in ("top1_correct", "rank", "score_top1", "score_best_correct")])
GALLERY_HEAD = ["video", "set", "problem_id", "type", "T", "hypo", "involved", "n_window_crops", "identity", "purity", "sampled_purity", "mixed",
                "tied_identities", "crops_per_part"]
PROBLEM_HEAD = ["video", "set", "problem_id", "type", "T", "hypo", "n_post_crops", "gt", "scored", "own_status", "own_rank", "own_score",
                "top1_hypo", "top1_identity", "top1_correct", "rank_first_correct", "verdict", "n_gallery_tracks"]


def fl(x) -> Optional[float]:
    return None if x is None else float(x)


def query_row(res: dict, tracks: List[Track], gt: Optional[str]) -> dict:
    h = res[(HEAD, "none")]
    own = res["own"]
    scored = res["scored"]
    top = tracks[h["top"]] if h["top"] is not None else None
    pos_own = None if own is None else int(np.nonzero(h["order"] == own)[0][0]) + 1
    row = {"query_gt": gt, "scored": int(scored), "own_status": res["status"], "own_rank": pos_own,
           "own_score": None if own is None else fl(res["scores"][HEAD][own]), "top1_hypo": None if top is None else top.hypo,
           "top1_identity": None if top is None else top.identity, "top1_purity": None if top is None else round(top.purity, 4),
           "top1_sampled_purity": None if top is None else round(top.sampled_purity, 4), "top1_mixed": None if top is None else int(top.mixed),
           "top1_score": None if top is None else fl(res["scores"][HEAD][h["top"]]),
           "top1_correct": int(h["top1_correct"]) if scored else None, "rank_first_correct": h["rank"],
           "top1_correct_dist": int(res[(HEAD, "dist")]["top1_correct"]) if scored else None,
           "rank_first_correct_dist": res[(HEAD, "dist")]["rank"], "verdict": verdict(res), "clean": int(res["clean"])}
    for v in VARIANTS:
        r = res[(v, "none")]
        sc = res["scores"][v]
        row.update({f"top1_correct_{v}": int(r["top1_correct"]) if scored else None, f"rank_{v}": r["rank"],
                    f"score_top1_{v}": None if r["top"] is None else fl(sc[r["top"]]),
                    f"score_best_correct_{v}": fl(sc[res["correct"]].max()) if res["correct"].any() else None})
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


def write_report(out: Path, res: dict, cfg: dict) -> None:
    agg = res["_agg"]
    L = ["# Recovery evaluation: post-event crops against the history", "",
         f"Dataset: `{cfg['dataset']}`. Templates: `{cfg['templates']}` (manifest sha256 `{cfg['manifest_sha256'][:12]}`). Problems: swap and switch "
         f"with a frame T. Videos evaluated: {len(res['videos_evaluated'])} (validation {res['per_set_videos'].get('validation', 0)}, test "
         f"{res['per_set_videos'].get('test', 0)}); without a template, skipped: {len(res['videos_skipped'])}"
         + (f" ({', '.join(res['videos_skipped'])})" if res["videos_skipped"] else "")
         + f"; no swap or switch problem with a frame, skipped: {len(res['videos_no_problems'])}"
         + (f" ({', '.join(res['videos_no_problems'])})" if res["videos_no_problems"] else "") + ".", "",
         "## Decisions", "",
         f"- Queries: the crops of the {cfg['queries']} hypotheses (`--post-queries`) at frames T+{cfg['post_offset']} .. "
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
         "(it is the history of the vehicle), so this measures whether re-ID can pick it out, not whether it exists.", "",
         "## Headline (variant mean, no gate)", ""]
    L += ["### all queries", ""] + table(HEAD_COLS, headline_rows(agg, HEAD, "none"))
    L += ["", "### clean queries (the queries whose GT is the majority, or tied for it, of a mixed gallery track are left out)", ""]
    L += table(HEAD_COLS, headline_rows(agg, HEAD, "none", "clean"))
    L += ["", "### all queries, distance gate (diagnostic)", ""] + table(HEAD_COLS, headline_rows(agg, HEAD, "dist"))
    L += ["", "## Correction tables: tracker status x re-ID top-1 (variant mean, no gate)", ""]
    for ty in (*EVENT_TYPES, "both"):
        m = metrics_of(agg_sum(agg, type=None if ty == "both" else ty, variant=HEAD, gate="none"))
        L += [f"### {ty} (n scored {m['n_scored']})", ""]
        L += table(["tracker status", "re-ID top-1 correct", "re-ID top-1 wrong", "total"],
                   [[s.replace("_", " "), m["table"][s]["top1_correct"], m["table"][s]["top1_wrong"],
                     m["table"][s]["top1_correct"] + m["table"][s]["top1_wrong"]] for s in STATUSES])
        L += ["", f"Corrected {m['corrected']} (own wrong {m['table']['own_wrong']['top1_correct']}, own absent {m['table']['own_absent']['top1_correct']}), "
                  f"harmed {m['harmed']}, net {m['net']:+d}.", ""]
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
    L += ["## By variant: which part of the history helps (both types)", ""]
    for gate in GATES:
        rows = []
        for v in ("start", "mid", "end", "mean", "max"):
            m = metrics_of(agg_sum(agg, variant=v, gate=gate))
            rows.append([v, m["n_scored"], rate(m["top1"], m["n_scored"]), pct(m["top3"]), f4(m["mean_rank"]), m["corrected"], m["harmed"], f"{m['net']:+d}"])
        L += [f"### {'no gate' if gate == 'none' else 'distance gate (diagnostic)'}", ""] + table(
            ["variant", "scored", "re-ID top-1", "top-3", "mean rank", "corrected", "harmed", "net"], rows) + [""]
    L += ["## Threshold: override the tracker only if the re-ID score >= t (variant mean, no gate, crop queries)", "",
          "Override = the top-1 track is not the own track, its score >= t and the own score (-inf if absent) is strictly lower; otherwise the "
          "tracker's assignment stays. `none` = no threshold (equal to the argmax tables except for exact ties). Full sweep: `threshold.csv`.", "",
          "- `net` = corrected - harmed. It counts no cost for linking a vehicle that is really new, so it is flat and favours t = 0.",
          "- `false_link` = queries that are NOT scored because no correct gallery track exists, whose tracker status is `own_absent` and whose GT "
          "is given (a new vehicle, not in the history), and whose top-1 score is >= t: re-ID would link each of them to a wrong history track. "
          "`net with false links` = corrected - harmed - false_link: the net that pays for them.", ""]
    for ty in (*EVENT_TYPES, "both"):
        un = res["unscored"][ty]
        L += [f"Unscored {ty} queries: {un['total']} (no GT {un['no_gt']}; GT given but no correct track in the gallery {un['no_correct_track']}: "
              f"own_absent = new vehicle, the false-link risk, **{un['new_vehicle']}**; own_wrong {un['no_correct_other']}).", ""]
    for ty in (*EVENT_TYPES, "both"):
        rows = [[("none" if r["threshold"] is None else f"{r['threshold']:.2f}"), r["overridden"], r["corrected"], r["harmed"], r["false_link"],
                 f"{r['net']:+d}", f"{r['net_with_false_links']:+d}", pct(r["accuracy"])]
                for r in res["threshold"][ty] if r["threshold"] in REPORT_THRESHOLDS]
        L += [f"### {ty} (n scored {res['threshold'][ty][0]['n_scored']}, new-vehicle queries {res['threshold'][ty][0]['n_new_vehicle']})", ""] + table(
            ["t", "overridden", "corrected", "harmed", "false_link", "net", "net with false links", "final accuracy"], rows) + [""]
    tl = res["track_level"]
    L += ["## Track-level queries (one per involved hypothesis: mean of its post crops, variant mean, no gate)", ""]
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
    sh = res["sheets"]
    L += ["", "## Sheets", ""]
    if sh["enabled"]:
        L += [f"{sh['n']} sheets in `sheets/<video>/<problem_id>.jpg` (index: `sheets/<video>/index.md`; rows = up to {cfg['sheet_queries']} post-event "
              f"crops per involved hypothesis, columns = the history tracks; a gallery of more than 16 tracks is split in parts `_p2.jpg`, ...)."]
        if sh["dropped"]:
            L += ["", f"`--max-sheets {cfg['max_sheets']}`: {sh['n']} sheets written, {sh['dropped']} dropped by the cap."]
        L += [f"- {v}: {x['n']} sheets" + (f"; {x['dropped']} dropped by --max-sheets" if x["dropped"] else "") + (f"; {x['note']}" if x["note"] else "")
              for v, x in sh["videos"].items() if x["note"] or x["dropped"]]
    else:
        L += ["Sheets are off (`--no-sheets`)."]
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
                for v in VARIANTS:
                    for g in GATES:
                        for sub in SUBSETS:
                            rows.append({**dict(zip(dims, kv)), "type": ty, "variant": v, "gate": g, "subset": sub,
                                         **flat(metrics_of(agg_sum(agg, **dict(zip(dims, kv)), type=None if ty == "both" else ty, variant=v, gate=g,
                                                                   subset=sub)))})
        if name == "per_set.csv":
            for ty in (*EVENT_TYPES, "both"):
                for v in VARIANTS:
                    for g in GATES:
                        for sub in SUBSETS:
                            rows.append({"set": "total", "type": ty, "variant": v, "gate": g, "subset": sub,
                                         **flat(metrics_of(agg_sum(agg, type=None if ty == "both" else ty, variant=v, gate=g, subset=sub)))})
        csv_write(out / name, rows)
    csv_write(out / "threshold.csv", [{"type": ty, **r} for ty, rs in res["threshold"].items() for r in rs])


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

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for ax, ty in zip(axes, types):
        rs = [r for r in res["threshold"][ty] if r["threshold"] is not None]
        ts = [r["threshold"] for r in rs]
        ax.plot(ts, [r["corrected"] for r in rs], color=GREEN, label="corrected")
        ax.plot(ts, [r["harmed"] for r in rs], color=REDC, label="harmed")
        ax.plot(ts, [r["false_link"] for r in rs], color="#8e44ad", label="false_link")
        ax.plot(ts, [r["net"] for r in rs], color=INK2, lw=2, label="net")
        ax.plot(ts, [r["net_with_false_links"] for r in rs], color=INK2, lw=2, ls="--", label="net with false links")
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_xlabel("minimum score t to override the tracker", fontsize=8)
        ax.set_ylabel("queries", fontsize=8)
        ax.set_title(f"{ty} (n scored {res['threshold'][ty][0]['n_scored']})", fontsize=9, color=INK2)
        ax.legend(fontsize=7, frameon=False)
        _style(ax)
    fig.tight_layout()
    fig.savefig(out / "plots" / "net_vs_threshold.png", dpi=120)
    plt.close(fig)

    vids = res["videos"]
    fig, ax = plt.subplots(figsize=(max(5.5, 0.5 * len(vids) + 3), 3.8))
    stacked(ax, [v["video_id"] for v in vids], [v["both"] for v in vids], "Per video: corrected / harmed / both right / both wrong")
    fig.tight_layout()
    fig.savefig(out / "plots" / "per_video.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- run

def swap_switch_problems(dataset: Path, vid: str) -> List[dict]:
    meta = json.loads((dataset / "videos" / vid / "meta.json").read_text(encoding="utf-8"))
    return [p for p in meta.get("problems", []) if p.get("frame") is not None and p.get("type") in EVENT_TYPES]


def run(dataset: Path, templates: Path, out: Path, post_frames: int = 10, post_offset: int = 0, history_window: int = 60, parts: int = 3,
        per_part: int = 2, queries: str = "involved", gate_m: float = 3.0, gate_speed: float = 40.0, make_plots: bool = True,
        sheets: bool = True, sheet_queries: int = 6, max_sheets: Optional[int] = None, videos_dir: Optional[Path] = None,
        annotation_dir: Optional[Path] = None) -> dict:
    dataset, templates, out = Path(dataset), Path(templates), Path(out)
    check_out_dir(out)
    if (out / "report.md").exists():
        raise SystemExit(f"{out / 'report.md'} exists; give a new --out (nothing is overwritten)")
    if queries not in ("involved", "all") or min(post_frames, history_window, parts, per_part, sheet_queries) < 1 or post_offset < 0:
        raise SystemExit("need --post-queries involved|all, --post-frames, --history-window, --parts, --per-part, --sheet-queries >= 1 and --post-offset >= 0")
    tpl_files = {f.stem: (s, f) for s in SETS for f in sorted((templates / s).glob("*.npz"))}
    if not tpl_files:
        raise SystemExit(f"no templates (validation/*.npz, test/*.npz) in {templates}")
    ids = sorted(p.parent.name for p in dataset.glob("videos/*/meta.json"))
    out.mkdir(parents=True, exist_ok=True)
    model = json.loads((templates / "manifest.json").read_text(encoding="utf-8")).get("model_name", "?")
    vindex = video_index(Path(videos_dir).resolve()) if sheets and videos_dir else None
    sp = {"queries": queries, "offset": post_offset, "post": post_frames, "window": history_window, "parts": parts, "per_part": per_part}
    agg: dict = {}
    thr = {ty: [] for ty in (*EVENT_TYPES, "both")}
    new_vehicle = {ty: [] for ty in (*EVENT_TYPES, "both")}                     # top-1 scores of the unscored own_absent queries with a GT
    unscored = {ty: {"no_gt": 0, "no_correct_track": 0, "new_vehicle": 0, "no_correct_other": 0, "total": 0} for ty in (*EVENT_TYPES, "both")}
    unique = {ty: set() for ty in (*EVENT_TYPES, "both")}
    track_level = {ty: {"n": 0, "scored": 0, "own_correct": 0, "top1_correct": 0, "corrected": 0, "harmed": 0} for ty in (*EVENT_TYPES, "both")}
    videos, status, no_problems = [], [], []
    skipped = [v for v in ids if v not in tpl_files]
    sheet_info: Dict[str, dict] = {}
    n_sheets = n_dropped = 0
    fq = open(out / "per_query.csv", "w", encoding="utf-8", newline="")
    fp = open(out / "per_problem.csv", "w", encoding="utf-8", newline="")
    fg = open(out / "gallery.csv", "w", encoding="utf-8", newline="")
    wq, wp = csv.DictWriter(fq, fieldnames=ROW_HEAD, restval=""), csv.DictWriter(fp, fieldnames=PROBLEM_HEAD, restval="")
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
        t0 = time.time()
        meta, crops, emb = load_video(dataset, vid, tfile, f"{split_name}/{vid}")
        fps_meta = (meta.get("crop_params") or {}).get("effective_fps")
        fps = float(fps_meta or DEFAULT_FPS)
        fps_source = "meta effective_fps" if fps_meta else f"default {DEFAULT_FPS:g} (effective_fps missing)"
        speed = own_speed(crops, fps)
        warn = speed["median_speed_mps"] is not None and speed["median_speed_mps"] > gate_speed
        U = {uid: unit(e) for uid, e in emb.items()}
        by_frame: Dict[int, List[Crop]] = {}                 # one index per video: the gallery and the queries read only their frames
        for c in sorted(crops.values(), key=lambda c: (c.frame, c.crop_uid)):
            by_frame.setdefault(c.frame, []).append(c)
        jobs: List[dict] = []
        n_vid_queries = 0
        for p in probs:
            T, inv = int(p["frame"]), [int(h) for h in dict.fromkeys(p["hypo_ids"])]
            ty = p["type"]
            st = {"video_id": vid, "set": split_name, "problem_id": p["problem_id"], "type": ty, "frame": T, "hypo_ids": inv,
                  "n_gallery_tracks": 0, "n_queries": 0, "n_scored": 0, "reason": ""}
            status.append(st)
            tracks = build_tracks(by_frame, T, history_window, parts, per_part)
            st["n_gallery_tracks"] = len(tracks)
            f0, f1 = T + post_offset, T + post_offset + post_frames - 1
            qc = [c for f in range(f0, f1 + 1) for c in by_frame.get(f, ()) if queries == "all" or c.hypo in inv]
            post: Dict[int, List[Crop]] = {}
            for c in qc:
                post.setdefault(c.hypo, []).append(c)
            if not tracks:
                st["reason"] = f"no gallery track: no crop in T-{history_window}..T-1"
                continue
            if not qc:
                st["reason"] = f"no post-event crop of the {queries} hypotheses in frames {f0}..{f1}"
                continue
            for t in tracks:
                wg.writerow({"video": vid, "set": split_name, "problem_id": p["problem_id"], "type": ty, "T": T, "hypo": t.hypo,
                             "involved": int(t.hypo in inv), "n_window_crops": len(t.crops), "identity": t.identity, "purity": round(t.purity, 4),
                             "sampled_purity": round(t.sampled_purity, 4), "mixed": int(t.mixed), "tied_identities": ";".join(t.tied),
                             "crops_per_part": ";".join(map(str, t.n_per_part))})
            gal = Gallery(tracks, U)
            results: Dict[str, dict] = {}
            for q in sorted(qc, key=lambda c: (c.frame, c.hypo, c.crop_uid)):
                res = evaluate(gal, U[q.crop_uid], q.identity, q.hypo, q.frame, q.position, fps, gate_m, gate_speed)
                results[q.crop_uid] = res
                k = q.frame - f0
                add_counts(agg, (split_name, vid, ty, k), res)
                if res["clean"]:
                    add_counts(agg, (split_name, vid, ty, k), res, "clean")
                for key in (ty, "both"):
                    unique[key].add(q.crop_uid)
                row = {"video": vid, "set": split_name, "problem_id": p["problem_id"], "type": ty, "T": T, "hypo": q.hypo, "frame": q.frame,
                       "offset": k, **query_row(res, tracks, q.identity)}
                wq.writerow(row)
                st["n_queries"] += 1
                st["n_scored"] += res["scored"]
                if res["scored"]:
                    h = res[(HEAD, "none")]
                    so = -np.inf if res["own"] is None else float(res["scores"][HEAD][res["own"]])
                    item = (float(res["scores"][HEAD][h["top"]]), so, float(h["top"] == res["own"]), float(h["top1_correct"]),
                            STATUSES.index(res["status"]))
                    thr[ty].append(item)
                    thr["both"].append(item)
                else:
                    top1_score = float(res["scores"][HEAD][res[(HEAD, "none")]["top"]])
                    for key in (ty, "both"):
                        u = unscored[key]
                        u["total"] += 1
                        if q.identity is None:
                            u["no_gt"] += 1
                            continue
                        u["no_correct_track"] += 1
                        if res["status"] == "own_absent":
                            u["new_vehicle"] += 1
                            new_vehicle[key].append(top1_score)
                        else:
                            u["no_correct_other"] += 1
            n_vid_queries += st["n_queries"]
            # track-level queries: one per involved hypothesis
            for h in inv:
                pc = post.get(h, [])
                if not pc:
                    continue
                gt = query_identity(pc)
                res = evaluate(gal, unit(np.mean([U[c.crop_uid] for c in pc], 0)), gt, h, f0, None, fps, gate_m, gate_speed)
                r, v = res[(HEAD, "none")], verdict(res)
                top = tracks[r["top"]]
                own = res["own"]
                wp.writerow({"video": vid, "set": split_name, "problem_id": p["problem_id"], "type": ty, "T": T, "hypo": h, "n_post_crops": len(pc),
                             "gt": gt, "scored": int(res["scored"]), "own_status": res["status"],
                             "own_rank": None if own is None else int(np.nonzero(r["order"] == own)[0][0]) + 1,
                             "own_score": None if own is None else fl(res["scores"][HEAD][own]), "top1_hypo": top.hypo, "top1_identity": top.identity,
                             "top1_correct": int(r["top1_correct"]) if res["scored"] else None, "rank_first_correct": r["rank"], "verdict": v,
                             "n_gallery_tracks": len(tracks)})
                for key in (ty, "both"):
                    tl = track_level[key]
                    tl["n"] += 1
                    tl["scored"] += res["scored"]
                    tl["own_correct"] += res["scored"] and res["status"] == "own_correct"
                    tl["top1_correct"] += res["scored"] and r["top1_correct"]
                    tl["corrected"] += v == "CORRECTED"
                    tl["harmed"] += v == "HARMED"
            if sheets:
                blocks, stats = [], {"n_queries": 0, "n_scored": 0, "own_correct": 0, "top1_correct": 0, "corrected": 0, "harmed": 0}
                for h in inv:
                    pc = post.get(h, [])
                    rows = []
                    for q in pick_queries(pc, sheet_queries):
                        res = results.get(q.crop_uid) or evaluate(gal, U[q.crop_uid], q.identity, q.hypo, q.frame, q.position, fps, gate_m, gate_speed)
                        r = res[(HEAD, "none")]
                        rows.append({"crop": q, "offset": q.frame - f0, "gt": q.identity, "status": res["status"], "scored": res["scored"],
                                     "why": "no GT" if q.identity is None else "no correct track in the gallery", "top1": r["top"],
                                     "top1_correct": r["top1_correct"], "rank": r["rank"], "verdict": verdict(res), "scores": res["scores"],
                                     "correct": res["correct"], "own": res["own"]})
                    for q in pc:
                        res = results.get(q.crop_uid) or evaluate(gal, U[q.crop_uid], q.identity, q.hypo, q.frame, q.position, fps, gate_m, gate_speed)
                        stats["n_queries"] += 1
                        stats["n_scored"] += res["scored"]
                        stats["own_correct"] += res["scored"] and res["status"] == "own_correct"
                        stats["top1_correct"] += res["scored"] and res[(HEAD, "none")]["top1_correct"]
                        stats["corrected"] += verdict(res) == "CORRECTED"
                        stats["harmed"] += verdict(res) == "HARMED"
                    blocks.append({"hypo": h, "title": f"h={h} (prediction id)" + ("" if pc else f"   no crop at frames {f0}..{f1}"), "rows": rows})
                if stats["n_queries"]:
                    jobs.append({"prob": p, "tracks": tracks, "blocks": blocks, "ctx_frame": f0, "ctx_crops": by_frame.get(f0, []), "stats": stats})
        if sheets:
            sh = recovery_sheets.write_video_sheets(
                out, vid, jobs, model=model, params=sp, videos_dir=Path(videos_dir).resolve() if videos_dir else None,
                annotation_dir=Path(annotation_dir).resolve() if annotation_dir else None, vindex=vindex,
                budget=None if max_sheets is None else max_sheets - n_sheets)
            n_sheets += sh["n"]
            n_dropped += sh["dropped"]
            sheet_info[vid] = {"n": sh["n"], "dropped": sh["dropped"], "note": sh["note"]}
        secs = round(time.time() - t0, 2)
        scored = int(agg_sum(agg, video=vid, variant=HEAD, gate="none")[1])
        print(f"[recovery] {vid} ({split_name}): {len(probs)} problems, {n_vid_queries} queries, {scored} scored, {secs} s", file=sys.stderr, flush=True)
        if warn:
            print(f"[recovery] WARNING {vid}: median own-track speed {speed['median_speed_mps']:.1f} m/s > gate speed {gate_speed:g} m/s "
                  f"(fps {fps:g}, {fps_source}): the gate is tighter than the vehicles move; check the video fps", file=sys.stderr, flush=True)
        videos.append({"video_id": vid, "set": split_name, "seconds": secs, "fps": fps, "fps_source": fps_source, **speed, "speed_warning": bool(warn),
                       "n_problems": len(probs), "n_queries": n_vid_queries})
        del meta, crops, emb, U
    fq.close()
    fp.close()
    fg.close()
    for v in videos:
        v["both"] = metrics_of(agg_sum(agg, video=v["video_id"], variant=HEAD, gate="none"))
        v["by_type"] = {ty: metrics_of(agg_sum(agg, video=v["video_id"], type=ty, variant=HEAD, gate="none")) for ty in EVENT_TYPES}
    res = {"videos": videos, "videos_evaluated": [v["video_id"] for v in videos], "videos_skipped": skipped, "videos_no_problems": no_problems,
           "per_set_videos": {s: sum(v["set"] == s for v in videos) for s in {v["set"] for v in videos}}, "problem_status": status,
           "threshold": {ty: sweep(items, new_scores=new_vehicle[ty]) for ty, items in thr.items()}, "track_level": track_level,
           "unscored": unscored, "unique_queries": {ty: len(u) for ty, u in unique.items()},
           "sheets": {"enabled": sheets, "dir": "sheets", "n": n_sheets, "dropped": n_dropped, "videos": sheet_info},
           "summary": {ty: {v: {g: metrics_of(agg_sum(agg, type=None if ty == "both" else ty, variant=v, gate=g)) for g in GATES} for v in VARIANTS}
                       for ty in (*EVENT_TYPES, "both")},
           "by_offset": {ty: [metrics_of(agg_sum(agg, type=None if ty == "both" else ty, offset=k, variant=HEAD, gate="none"))
                              for k in range(post_frames)] for ty in (*EVENT_TYPES, "both")},
           "_agg": agg}
    cfg = {"post_frames": post_frames, "post_offset": post_offset, "history_window": history_window, "parts": parts, "per_part": per_part,
           "queries": queries, "gate_m": gate_m, "gate_speed_mps": gate_speed, "sheets": sheets, "sheet_queries": sheet_queries,
           "max_sheets": max_sheets, "plots": make_plots, "dataset": str(dataset.resolve()), "templates": str(templates.resolve()),
           "manifest_sha256": sha256_file(templates / "manifest.json"), "meta_sha256": meta_digest(dataset),
           "n_videos_evaluated": len(videos), "n_videos_skipped": len(skipped), "n_videos_no_problems": len(no_problems)}
    write_report(out, res, cfg)
    write_csvs(out, res, cfg)
    if make_plots and videos:
        plots(out, res, cfg)
    (out / "metrics.json").write_text(json.dumps(clean(res), indent=2, default=float), encoding="utf-8")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return clean(res)


def headline(r: dict) -> str:
    """Tracker accuracy (overall, linked tracks, own status counts), re-ID top-1, corrected, harmed, false links, nets and n (both types, mean, no gate)."""
    m = r["summary"]["both"][HEAD]["none"]
    t0 = r["threshold"]["both"][0]
    return (f"tracker_acc={f4(m['tracker_acc'])} tracker_acc_linked={f4(m['tracker_acc_linked'])} "
            f"own_correct/wrong/absent={m['own_correct']}/{m['own_wrong']}/{m['own_absent']} reid_top1={f4(m['top1'])} corrected={m['corrected']} "
            f"harmed={m['harmed']} false_link={t0['false_link']} net={m['net']:+d} net_with_false_links={t0['net_with_false_links']:+d} "
            f"n_scored={m['n_scored']} (queries {m['n_queries']})")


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
    ap.add_argument("--post-frames", type=positive_int, default=10, help="number of frames after the event used as queries")
    ap.add_argument("--post-offset", type=int, default=0, help="first query frame = T + offset")
    ap.add_argument("--history-window", type=positive_int, default=60, help="history = frames T-window .. T-1")
    ap.add_argument("--parts", type=positive_int, default=3, help="contiguous groups of a track's history (3 = start / mid / end)")
    ap.add_argument("--per-part", type=positive_int, default=2, help="sampled crops per group")
    ap.add_argument("--post-queries", choices=["involved", "all"], default="involved")
    ap.add_argument("--gate-m", type=float, default=3.0)
    ap.add_argument("--gate-speed-mps", type=float, default=40.0)
    ap.add_argument("--videos-dir", type=Path, default=None, help="sheets: folder of the videos (context panel)")
    ap.add_argument("--annotation-dir", type=Path, default=None, help="sheets: folder of <video>.xml")
    ap.add_argument("--sheet-queries", type=positive_int, default=6, help="sheets: post-event crops per involved hypothesis")
    ap.add_argument("--no-sheets", action="store_true")
    ap.add_argument("--max-sheets", type=positive_int, default=None)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    if (a.videos_dir is None) != (a.annotation_dir is None) and not a.no_sheets:
        print("WARNING: the context panel of the sheets needs both --videos-dir and --annotation-dir; the sheets get no panel", file=sys.stderr)
    r = run(a.dataset, a.templates, a.out, a.post_frames, a.post_offset, a.history_window, a.parts, a.per_part, a.post_queries, a.gate_m,
            a.gate_speed_mps, not a.no_plots, not a.no_sheets, a.sheet_queries, a.max_sheets, a.videos_dir, a.annotation_dir)
    print(f"{headline(r)} out={a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
