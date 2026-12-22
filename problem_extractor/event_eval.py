"""Swap / switch event evaluation from kit templates (docs/FULL_EVAL.md section 4).

  python -m problem_extractor.event_eval --dataset <out_dir>/track_set --templates <work>/templates/<model>__<preproc> --out <dir>

Per swap / switch problem with a frame T, per involved hypothesis h (one query each; a hypothesis listed twice counts once):
- Query crops = crops of h with T - window <= frame < T (strictly before T, all segments of h). Query identity = most
  frequent crop identity_id (ties: smaller id, numeric order for digit strings).
- Gallery = crops at frame T, in three scopes computed in every run:
  minus_own (headline) = every hypothesis at T except h itself (the other involved hypothesis stays: a switch's correct match is h2 at T);
  all = every hypothesis at T, h included (h's own continuation is often top-1 by construction: reported, not the headline);
  others = hypotheses not in hypo_ids (docs/PROBLEM_REID_V2.md 5b).
- Pairs = (query crop, gallery crop); positive = same non-null identity_id, negative = both non-null and different,
  otherwise excluded.
- Score = cosine to the query (mean: cosine of the mean of unit vectors; max: best crop), as reid_problem.query_score.
- Gates: motion = gallery box centre within --gate-radius-px of the kalman_pred_box of h (none = not gated);
  road = gallery road position within --gate-road-m + --gate-road-speed-mps * (T - last query frame) / fps metres of the
  last query crop (an unreliable position on either side = not gated). Settings: none, motion, road, motion+road
  (minus_own); none and motion (all, others). A gate that removes every candidate is a miss.
Embeddings are the template rows joined on crop_uid (check_alignment of the kit refuses a mismatch). Videos are processed
one at a time; only the per-query rows and compact pair arrays are kept (ponytail: ~6 bytes per pair, all kept in memory).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass
from functools import reduce
from operator import or_
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

from . import event_check
from .pipeline import check_out_dir
from .reid_problem import (BINS, MIN_NEG_FOR_TAR, VARIANTS, centre_dist, exact_auc, meta_digest,
                           pct, query_score, tar_at_far, unit)
from reid_data import load_dataset  # noqa: E402  (the kit is on sys.path after the reid_problem import)
from reid_eval.common import sha256_file  # noqa: E402
from reid_eval.matches import BG, GREEN, GREY, INK, ORANGE, RED, _put, _Tiles  # noqa: E402
from reid_eval.templates import SETS, check_alignment, load_video_npz  # noqa: E402

EVENT_TYPES = ("swap", "switch")
SETTINGS = ("none", "motion", "road", "motion_road")
SETTING_LABEL = {"none": "none", "motion": "motion", "road": "road", "motion_road": "motion+road"}
SCOPES = ("minus_own", "all", "others")
SCOPE_SETTINGS = {"minus_own": SETTINGS, "all": SETTINGS[:2], "others": SETTINGS[:2]}
SCOPE_TEXT = {
    "minus_own": "every hypothesis at T except the query's own (the other involved hypothesis stays: a switch's correct match "
                 "is h2 at T). Headline",
    "all": "every hypothesis at T including the query's own. Inflated: the tracker's own continuation is in the gallery and is "
           "often top-1 by construction (the case the tracker got right), so it is reported but never the headline",
    "others": "only hypotheses that are not in hypo_ids (the scope of docs/PROBLEM_REID_V2.md 5b)"}
DIST_BINS = ("<20 m", "20-40 m", ">=40 m", "unknown")
KP_BINS = tuple(n for n, _, _ in BINS) + ("unknown",)
SCORED = "scored"
SCOPE_NO_CROP = "no history crop before T"
SCOPE_NO_ID = "no identity on history crops before T"
NO_POSITIVE = "no candidate with the query identity in the gallery"
DEFAULT_WINDOW = 60
DEFAULT_FPS = 30.0
MAX_HISTORY_TILES = 6
# bits of the per-pair flags
MOTION, ROAD, OWN, INVOLVED = 1, 2, 4, 8


@dataclass
class Crop:
    crop_uid: str
    path: Path
    frame: int
    hypo: int
    identity: Optional[str]
    bbox: Tuple[float, float, float, float]      # x, y, w, h
    position: Optional[Tuple[float, float]]      # road (m), None unless position_reliable
    distance: Optional[float]                    # from the camera (m), None unless position_reliable
    n_visible: Optional[int]
    occluded: Optional[bool] = None              # the annotation's occluded flag (None = unknown)
    vis: Optional[int] = None                    # visible keypoints as a bit mask (bit k = keypoint k visible); None = no keypoint information


@dataclass
class Gal:
    crop: Crop
    score: Dict[str, float]    # variant -> cosine
    motion_ok: bool
    road_ok: bool
    own: bool                  # the crop is the query's own hypothesis
    involved: bool             # the crop's hypothesis is in hypo_ids


@dataclass
class Query:
    row: dict
    crops: List[Crop]
    gallery: List[Gal]         # scope "all"


def in_scope(scope: str, own: bool, involved: bool) -> bool:
    return scope == "all" or (scope == "minus_own" and not own) or (scope == "others" and not involved)


def load_video(dataset: Path, vid: str, tpl_file: Path, where: str):
    """(meta, {crop_uid: Crop}, {crop_uid: embedding}); the template must match the loader records exactly."""
    recs = load_dataset(dataset, video_ids=[vid], verbose=False, check_files=False, sample_images=0)
    tpl = load_video_npz(tpl_file)
    check_alignment(tpl, recs, where)
    emb = dict(zip(tpl["crop_uid"].tolist(), tpl["emb"]))
    paths = {r.crop_uid: r.path for r in recs}
    meta = json.loads((dataset / "videos" / vid / "meta.json").read_text(encoding="utf-8"))
    crops: Dict[str, Crop] = {}
    for t in meta["tracks"]:
        hypo = int(t["hypo_id"]) if "hypo_id" in t else int(str(t["track_id"]).split("_")[0])
        for c in t["crops"]:
            uid = f"{vid}/{c['crop_file'].replace(chr(92), '/').lstrip('/')}"
            pos = c.get("position_road_m") if c.get("position_reliable") else None
            kp = c.get("keypoints")
            ident = c.get("identity_id")
            idx = (kp or {}).get("visible_indices")
            if idx is None and kp and kp.get("visible") is not None:
                idx = [k for k, v in enumerate(kp["visible"]) if v]
            crops[uid] = Crop(uid, paths[uid], int(c["frame"]), hypo, None if ident is None else str(ident),
                              tuple(c["bbox"]), (float(pos[0]), float(pos[1])) if pos else None,
                              c.get("distance_m") if pos else None, int(kp["n_visible"]) if kp else None, c.get("occluded_annot"),
                              None if idx is None else reduce(or_, (1 << int(k) for k in idx), 0))
    return meta, crops, emb


def query_identity(crops: Sequence[Crop]) -> Optional[str]:
    votes = Counter(c.identity for c in crops if c.identity is not None)
    if not votes:
        return None
    best = [i for i, n in votes.items() if n == max(votes.values())]
    return min(best, key=lambda i: (0, int(i), i) if i.isdigit() else (1, 0, i))  # numeric order for digit strings


def dist_bin(d: Optional[float]) -> str:
    return "unknown" if d is None else "<20 m" if d < 20 else "20-40 m" if d < 40 else ">=40 m"


def kp_bin(n: Optional[int]) -> str:
    return "unknown" if n is None else next((name for name, lo, hi in BINS if lo <= n <= hi), "unknown")


def pass_gate(setting: str, g: Gal) -> bool:
    return {"none": True, "motion": g.motion_ok, "road": g.road_ok, "motion_road": g.motion_ok and g.road_ok}[setting]


def col(scope: str, metric: str, variant: str, setting: str) -> str:
    return f"{scope}_{metric}_{variant}_{setting}"


def new_row(vid: str, prob: dict, hypo: int) -> dict:
    row = {"video_id": vid, "set": "", "problem_id": prob["problem_id"], "type": prob["type"], "frame": prob["frame"], "hypo": hypo,
           "identity": None, "event_status": (prob.get("event_check") or {}).get("status"), "status": SCOPE_NO_CROP, "base": SCOPE_NO_CROP, "n_query_crops": 0, "lost": False, "kalman": False,
           "last_frame": None, "last_distance_m": None, "road_allowed_m": None, "dist_bin": "unknown", "kp_bin": "unknown",
           "own_at_T_is_positive": None, "top1_is_own": None}
    for sc in SCOPES:
        row.update({f"n_gallery_{sc}": 0, f"n_positive_{sc}": 0})
        for s in SCOPE_SETTINGS[sc]:
            for v in VARIANTS:
                row.update({col(sc, m, v, s): None for m in ("top1", "top3", "rank")})
    return row


def status_of(row: dict, scope: str) -> str:
    """Why a query is not scored in a scope, or SCORED."""
    if row["base"] != "ok":
        return row["base"]
    return SCORED if row[f"n_positive_{scope}"] else NO_POSITIVE


def evaluate_query(vid: str, prob: dict, hypo: int, qcrops: List[Crop], gallery: List[Crop], emb: Dict[str, np.ndarray],
                   radius: float, road_m: float, road_speed: float = 40.0, fps: float = DEFAULT_FPS) -> Query:
    """gallery = every crop at T (scope all); the scopes are cut from it."""
    qcrops = sorted(qcrops, key=lambda c: c.frame)
    row = new_row(vid, prob, hypo)
    info = (prob.get("history") or {}).get(str(hypo)) or {}
    kal = info.get("kalman_pred_box")
    row.update(lost=bool(info.get("lost_frames")), kalman=kal is not None)
    if not qcrops:
        return Query(row, [], [])
    last = qcrops[-1]
    qid = query_identity(qcrops)
    allowed = road_m + road_speed * (prob["frame"] - last.frame) / fps
    row.update(identity=qid, n_query_crops=len(qcrops), last_frame=last.frame, last_distance_m=last.distance,
               road_allowed_m=allowed, dist_bin=dist_bin(last.distance), kp_bin=kp_bin(last.n_visible),
               base="ok" if qid is not None else SCOPE_NO_ID)
    qvecs = np.stack([emb[c.crop_uid] for c in qcrops])
    gal = []
    for g in gallery:
        gal.append(Gal(g, {v: query_score(qvecs, emb[g.crop_uid], v) for v in VARIANTS},
                       kal is None or centre_dist(g.bbox, kal) <= radius,
                       last.position is None or g.position is None or
                       float(np.hypot(g.position[0] - last.position[0], g.position[1] - last.position[1])) <= allowed,
                       g.hypo == hypo, g.hypo in prob["hypo_ids"]))
    # compact pair table, scope "all": every (query crop, gallery crop); label 1 / 0 / -1 (excluded)
    Q = np.stack([unit(v) for v in qvecs])
    G = np.stack([unit(emb[g.crop_uid]) for g in gallery]) if gallery else np.zeros((0, Q.shape[1]))
    lab = np.full((len(qcrops), len(gallery)), -1, np.int8)
    for i, qc in enumerate(qcrops):
        for j, g in enumerate(gallery):
            if qc.identity is not None and g.identity is not None:
                lab[i, j] = qc.identity == g.identity
    flags = np.array([MOTION * g.motion_ok | ROAD * g.road_ok | OWN * g.own | INVOLVED * g.involved for g in gal], np.uint8)
    row["_pairs"] = {"score": (Q @ G.T).astype(np.float32).ravel(), "label": lab.ravel(), "flags": np.tile(flags, len(qcrops))}
    if qid is None:
        row["status"] = status_of(row, "minus_own")
        return Query(row, qcrops, gal)
    for sc in SCOPES:
        cand = [g for g in gal if in_scope(sc, g.own, g.involved)]
        row[f"n_gallery_{sc}"] = len(cand)
        row[f"n_positive_{sc}"] = sum(g.crop.identity == qid for g in cand)
        if not row[f"n_positive_{sc}"]:
            continue
        for s in SCOPE_SETTINGS[sc]:
            for v in VARIANTS:
                order = sorted((g for g in cand if pass_gate(s, g)), key=lambda g: (-g.score[v], g.crop.crop_uid))
                hit = [k for k, g in enumerate(order) if g.crop.identity == qid]
                row[col(sc, "top1", v, s)] = bool(hit) and hit[0] == 0
                row[col(sc, "top3", v, s)] = bool(hit) and hit[0] < 3
                row[col(sc, "rank", v, s)] = hit[0] + 1 if hit else None
        if sc == "all":
            top = min(cand, key=lambda g: (-g.score["mean"], g.crop.crop_uid))
            row["top1_is_own"] = top.own
    own = next((g for g in gal if g.own), None)
    row["own_at_T_is_positive"] = None if own is None else own.crop.identity == qid
    row["status"] = status_of(row, "minus_own")
    return Query(row, qcrops, gal)


def evaluate_video(vid: str, meta: dict, crops: Dict[str, Crop], emb, radius: float, road_m: float, road_speed: float,
                   window: int, fps: float):
    """[(problem, [Query])] for the swap / switch problems with a frame, plus the ids of the problems without a frame."""
    by_hypo: Dict[int, List[Crop]] = {}
    at_frame: Dict[int, List[Crop]] = {}
    for c in crops.values():
        by_hypo.setdefault(c.hypo, []).append(c)
        at_frame.setdefault(c.frame, []).append(c)
    out, no_frame = [], []
    for p in meta.get("problems", []):
        if p["type"] not in EVENT_TYPES:
            continue
        if p["frame"] is None:
            no_frame.append(p["problem_id"])
            continue
        t = p["frame"]
        gallery = sorted(at_frame.get(t, []), key=lambda c: (c.hypo, c.crop_uid))
        qs = [evaluate_query(vid, p, h, [c for c in by_hypo.get(h, []) if t - window <= c.frame < t], gallery, emb, radius, road_m,
                             road_speed, fps) for h in dict.fromkeys(p["hypo_ids"])]
        out.append((p, qs))
    return out, no_frame


# ---------------------------------------------------------------- metrics

def nan_none(x: float) -> Optional[float]:
    return None if x != x else float(x)


def metrics(rows: List[dict], scope: str = "minus_own") -> dict:
    scored = [r for r in rows if status_of(r, scope) == SCORED]
    res: dict = {"n_queries": len(rows), "n_scored": len(scored), "settings": {},
                 "skipped": dict(Counter(status_of(r, scope) for r in rows if status_of(r, scope) != SCORED))}
    if scope == "all":
        own = [r["top1_is_own"] for r in scored if r["top1_is_own"] is not None]
        res["top1_is_own"] = {"n": len(own), "rate": float(np.mean(own)) if own else None}
    for s in SCOPE_SETTINGS[scope]:
        m: dict = {}
        for v in VARIANTS:
            ranks = [r[col(scope, "rank", v, s)] for r in scored if r[col(scope, "rank", v, s)] is not None]
            m.update({f"top1_{v}": float(np.mean([r[col(scope, "top1", v, s)] for r in scored])) if scored else None,
                      f"top3_{v}": float(np.mean([r[col(scope, "top3", v, s)] for r in scored])) if scored else None,
                      f"mean_rank_{v}": float(np.mean(ranks)) if ranks else None, f"n_ranked_{v}": len(ranks)})
        sc, lab = [], []
        for r in rows:
            p = r.get("_pairs")
            if p is None:
                continue
            f = p["flags"]
            ok = np.ones(len(f), bool) if scope == "all" else ((f & OWN) == 0) if scope == "minus_own" else ((f & INVOLVED) == 0)
            if s in ("motion", "motion_road"):
                ok &= (f & MOTION) != 0
            if s in ("road", "motion_road"):
                ok &= (f & ROAD) != 0
            sc.append(p["score"][ok])
            lab.append(p["label"][ok])
        sc, lab = (np.concatenate(sc), np.concatenate(lab)) if sc else (np.zeros(0), np.zeros(0, np.int8))
        pos, neg = sc[lab == 1], sc[lab == 0]
        m.update(n_pos=len(pos), n_neg=len(neg), n_excluded=int((lab == -1).sum()),
                 auc=nan_none(exact_auc(pos, neg)), tar_at_far_1pct=tar_at_far(pos, neg))
        res["settings"][s] = m
    return res


def breakdowns(rows: List[dict]) -> Dict[str, Dict[str, dict]]:
    """Headline scope (minus_own) only."""
    def by(key, names=None):
        vals = names or sorted({key(r) for r in rows})
        return {n: metrics([r for r in rows if key(r) == n]) for n in vals}
    return {"type": by(lambda r: r["type"], EVENT_TYPES),
            "lost": by(lambda r: "any gap in window" if r["lost"] else "no gap in window",
                       ("any gap in window", "no gap in window")),
            "distance": by(lambda r: r["dist_bin"], DIST_BINS), "keypoints": by(lambda r: r["kp_bin"], KP_BINS),
            "set": by(lambda r: r["set"]), "video": by(lambda r: r["video_id"])}


# ---------------------------------------------------------------- sheets

def draw_sheet(prob: dict, qs: List[Query], topk: int, tile: int = 104) -> np.ndarray:
    """Header: result per gate setting (scope minus_own). One row per query: history crops, then the top gallery crops of
    scope minus_own (no gate); the line of the query says whether the own crop would be top-1 in scope all."""
    pad, cols = 6, MAX_HISTORY_TILES + topk
    tiles = _Tiles(tile)
    lines = [f"{prob['problem_id']}  type={prob['type']}  {event_check.t_text(prob)}  hypotheses {prob['hypo_ids']}  GT ids {prob['gt_ids']}"
             f"  gallery=minus_own" + (f"  note: {prob['note']}" if prob.get("note") else "")]
    for s in SETTINGS:
        res = ", ".join(f"h{q.row['hypo']} " + ("top-1 hit" if q.row[col("minus_own", "top1", "mean", s)] else "miss")
                        if q.row["status"] == SCORED else f"h{q.row['hypo']} skipped" for q in qs)
        lines.append(f"gate {SETTING_LABEL[s]}: {res}")
    head = 16 * len(lines) + 8
    row_h = tile + 52
    canvas = np.full((head + row_h * max(len(qs), 1), pad + cols * (tile + pad), 3), BG, np.uint8)
    for i, t in enumerate(lines):
        _put(canvas, t, (pad, 16 * (i + 1)), 0.45, INK)
    for r, q in enumerate(qs):
        y = head + r * row_h
        row = q.row
        own = {None: "", True: "  all scope: own crop is top-1", False: "  all scope: own crop is not top-1"}[row["top1_is_own"]]
        _put(canvas, f"query h{row['hypo']}  identity {row['identity']}  {row['n_query_crops']} history crops  "
                     f"status: {row['status']}{own}", (pad, y + 12), 0.42, INK)
        y0 = y + 18
        picks = sorted(set(np.linspace(0, len(q.crops) - 1, min(MAX_HISTORY_TILES, len(q.crops))).round().astype(int))) \
            if q.crops else []
        for k, i in enumerate(picks):
            c = q.crops[i]
            x = pad + k * (tile + pad)
            canvas[y0:y0 + tile, x:x + tile] = tiles.get(c)
            cv2.rectangle(canvas, (x - 1, y0 - 1), (x + tile, y0 + tile), GREY, 1)
            _put(canvas, f"{c.frame - prob['frame']:+d} id {c.identity}", (x + 1, y0 + tile + 12), 0.36)
        shown = sorted((g for g in q.gallery if not g.own), key=lambda g: (-g.score["mean"], g.crop.crop_uid))[:topk]
        for k, g in enumerate(shown):
            x = pad + (MAX_HISTORY_TILES + k) * (tile + pad)
            canvas[y0:y0 + tile, x:x + tile] = tiles.get(g.crop)
            flag = None if g.crop.identity is None or row["identity"] is None else g.crop.identity == row["identity"]
            colour = GREY if flag is None else GREEN if flag else RED
            cv2.rectangle(canvas, (x - 1, y0 - 1), (x + tile, y0 + tile), colour, 3)
            _put(canvas, f"h{g.crop.hypo} {g.score['mean']:.3f} id {g.crop.identity}", (x + 1, y0 + tile + 12), 0.36)
            out = [n for n, ok in (("mot", g.motion_ok), ("road", g.road_ok)) if not ok]
            _put(canvas, ("POS " if flag else "NEG " if flag is not None else "?? ") + ("out:" + "+".join(out) if out else "in gates"),
                 (x + 1, y0 + tile + 24), 0.36, ORANGE if out else (90, 90, 90))
    return canvas


SHEET_ERRORS = (RuntimeError, OSError, cv2.error)   # a sheet that cannot be written is reported, it does not stop the evaluation


def no_sheets_line(sh: dict) -> Optional[str]:
    """`no sheets written, reason: ...` (report and stdout of the three evaluations) when sh["n"] == 0, else None.
    sh = {"enabled", "off_reason", "n", "dropped", "videos": {video: {"n", "dropped", "error"?}}, "n_problems"?, "skip_text"?}
    (n_problems = problems with an event frame in the evaluated videos, skip_text = why such a problem gets no sheet)."""
    if sh["n"]:
        return None
    errors = [f"{v}: {x['error']}" for v, x in sh["videos"].items() if x.get("error")]
    if not sh["enabled"]:
        why = sh["off_reason"]
    elif errors:
        why = "write errors (" + "; ".join(errors[:3]) + (f"; ... {len(errors) - 3} more" if len(errors) > 3 else "") + ")"
    elif sh["dropped"]:
        why = f"all {sh['dropped']} dropped by --max-sheets"
    elif sh.get("n_problems"):
        why = f"{sh['n_problems']} problems with an event frame, all skipped: {sh['skip_text']}"
    else:
        why = "no swap / switch problem with an event frame in the evaluated videos"
    return f"no sheets written, reason: {why}"


def write_sheets(out: Path, vid: str, items: List[Tuple[dict, List[Query]]], topk: int) -> None:
    d = out / "sheets" / vid
    d.mkdir(parents=True, exist_ok=True)
    md = [f"# Event sheets: video {vid}", "",
          "| problem | type | T | hypotheses | GT ids | top-1 (mean, no gate, minus_own) |", "|---|---|---|---|---|---|"]
    for p, qs in items:
        if not cv2.imwrite(str(d / f"{p['problem_id']}.jpg"), draw_sheet(p, qs, topk), [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise RuntimeError(f"cannot write the sheet of {p['problem_id']}")
        res = ", ".join(f"h{q.row['hypo']}: " + ("hit" if q.row[col("minus_own", "top1", "mean", "none")] else "miss")
                        if q.row["status"] == SCORED else f"h{q.row['hypo']}: skipped ({q.row['status']})" for q in qs)
        md.append(f"| [{p['problem_id']}]({p['problem_id']}.jpg) | {p['type']} | {p['frame']} | {p['hypo_ids']} | {p['gt_ids']} | {res} |")
    (d / "index.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- report and outputs

def table(head: Sequence[str], rows: Sequence[Sequence]) -> List[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def f4(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def rate(x: Optional[float], n: int) -> str:
    return f"{pct(x)} (n={n})"


def auc_str(m: dict) -> str:
    return f"{f4(m['auc'])} ({m['n_pos']} pos / {m['n_neg']} neg pairs)"


def tar_str(m: dict) -> str:
    t = m["tar_at_far_1pct"]
    return f"{'n/a' if t is None else format(100 * t['tar'], '.1f') + '%'} ({m['n_neg']} neg)"


def flat(prefix: str, m: dict) -> dict:
    out = {f"{prefix}n_queries": m["n_queries"], f"{prefix}n_scored": m["n_scored"]}
    for s in SETTINGS:
        st = m["settings"][s]
        out.update({f"{prefix}top1_mean_{s}": st["top1_mean"], f"{prefix}top3_mean_{s}": st["top3_mean"], f"{prefix}auc_{s}": st["auc"]})
    return out


def scope_table(m: dict, settings: Sequence[str]) -> List[str]:
    head = ["gate", "top-1 mean", "top-1 max", "top-3 mean", "top-3 max", "mean rank (mean)", "pair AUC", "TAR@FAR 1%"]
    rows = []
    for s in settings:
        st, n = m["settings"][s], m["n_scored"]
        rows.append([SETTING_LABEL[s], rate(st["top1_mean"], n), rate(st["top1_max"], n), rate(st["top3_mean"], n), rate(st["top3_max"], n),
                     "n/a" if st["mean_rank_mean"] is None else f"{st['mean_rank_mean']:.2f} (n={st['n_ranked_mean']})",
                     auc_str(st), tar_str(st)])
    return table(head, rows)


def skipped_text(m: dict) -> str:
    return ", ".join(f"{n} '{k}'" for k, n in sorted(m["skipped"].items())) or "none"


def write_report(out: Path, res: dict, cfg: dict) -> None:
    ov, sc = res["overall"], res["scopes"]
    win = {"override": "set with --window", "meta": "from window_frames of meta.json",
           "fallback": f"FALLBACK: meta.json has no window_frames and --window was not given, {DEFAULT_WINDOW} assumed"}[cfg["window_source"]]
    lines = [
        "# Swap / switch event evaluation (track set + templates)", "",
        f"Dataset: `{cfg['dataset']}`. Templates: `{cfg['templates']}` (manifest sha256 `{cfg['manifest_sha256'][:12]}`). "
        f"Window: {cfg['window']} frames ({win}). Gates: motion radius {cfg['gate_radius_px']} px; road radius "
        f"{cfg['gate_road_m']} m + {cfg['gate_road_speed_mps']} m/s x (T - last query frame) / fps.", "",
        f"Videos evaluated: {len(res['videos_evaluated'])}. Videos with swap / switch problems but no template (not in the split), "
        f"skipped: {len(res['videos_skipped'])}" + (f" ({', '.join(res['videos_skipped'])})" if res["videos_skipped"] else "") + ". "
        f"Problems evaluated: {res['n_problems']}. Problems without an event frame (switch whose h2 has no box): {res['n_no_frame']}. "
        f"Check from the labels: {res['event_check_line']} (still scored; column `event_status` of event_results.csv).", "",
        "## Headline: gallery scope minus_own", "",
        f"Gallery = {SCOPE_TEXT['minus_own']}. Queries: {ov['n_queries']}. Scored (the gallery has a candidate with the query "
        f"identity): {ov['n_scored']}. Skipped: {skipped_text(ov)}.", "",
        "Scored / queries per type: " + ", ".join(f"{k} {m['n_scored']} of {m['n_queries']}" for k, m in res["breakdowns"]["type"].items())
        + ". Per split set: " + (", ".join(f"{k} {m['n_scored']} of {m['n_queries']}" for k, m in res["breakdowns"]["set"].items()) or "none") + ".", "",
        "Top-1 / top-3 over scored queries; mean rank = mean rank of the first positive among the candidates left by the gate "
        "(queries whose positives are all gated out have no rank and count as a miss in top-1 / top-3); "
        "pair AUC over the pairs left by the gate.", ""]
    lines += scope_table(ov, SETTINGS)
    lines += ["", "## Other gallery scopes (compact)", ""]
    for name in ("all", "others"):
        m = sc[name]
        lines += [f"### Scope {name}", "", f"Gallery = {SCOPE_TEXT[name]}. Queries: {m['n_queries']}. Scored: {m['n_scored']}. "
                  f"Skipped: {skipped_text(m)}."]
        if name == "all":
            t = m["top1_is_own"]
            lines += ["", f"Top-1 (no gate, mean) is the query's own crop in {pct(t['rate'])} of the scored queries (n={t['n']}). "
                          "`own_at_T_is_positive` and `top1_is_own` are in event_results.csv."]
        lines += [""] + scope_table(m, SCOPE_SETTINGS[name]) + [""]
    titles = {"type": "problem type", "lost": "lost (any gap in the window)", "distance": "distance from camera of the query's last crop",
              "keypoints": "visible keypoints of the query's last crop", "set": "split set (validation / test)", "video": "video"}
    for key, groups in res["breakdowns"].items():
        lines += ["", f"## By {titles[key]}", "",
                  "Scope minus_own. Top-1 (mean variant) per gate setting; pair AUC without gate.", ""]
        rows = []
        for name, m in groups.items():
            st = m["settings"]
            rows.append([name, m["n_queries"], m["n_scored"]] + [rate(st[s]["top1_mean"], m["n_scored"]) for s in SETTINGS]
                        + [auc_str(st["none"])])
        lines += table(["group", "queries", "scored"] + [f"top-1 {SETTING_LABEL[s]}" for s in SETTINGS] + ["AUC"], rows)
    sh = res["sheets"]
    lines += ["", "## Sheets", "", no_sheets_line(sh) or f"{sh['n']} sheets in `sheets/<video>/<problem_id>.jpg` (index: `sheets/<video>/index.md`)."]
    lines += [f"- {v}: sheets not written ({x['error']})" for v, x in sh["videos"].items() if x.get("error")]
    lines += ["", "## Definitions", "",
              "- Query: one per involved hypothesis h (listed twice = once) of a swap / switch problem with a frame T. Query crops = "
              f"crops of h (all segments) with T - {cfg['window']} <= frame < T (strictly before T). Skipped: '{SCOPE_NO_CROP}', '{SCOPE_NO_ID}'.",
              "- Query identity: most frequent crop identity_id of the query crops (ties: smaller id, numeric order).",
              "- Gallery: the crops at frame T of the video, in three scopes (every run): " + "; ".join(
                  f"**{k}** = {v}" for k, v in SCOPE_TEXT.items()) + ". Nothing is pooled across problems. "
              f"A query is scored in a scope only if its gallery has a candidate with the query identity; otherwise '{NO_POSITIVE}'.",
              "- Pair: (query crop, gallery crop); positive = same non-null identity_id, negative = both non-null and different, "
              "otherwise excluded. Pairs are built for every query with a history crop, in the gallery of the scope, with the gate "
              "status of the gallery crop.",
              "- Score: cosine; mean = cosine of the mean of the unit query vectors, max = best query crop.",
              f"- Motion gate: gallery box centre within {cfg['gate_radius_px']} px of kalman_pred_box (null = not gated). "
              f"Road gate: road position within {cfg['gate_road_m']} m + {cfg['gate_road_speed_mps']} m/s x (T - last query frame) / fps "
              "of the last query crop before T (fps = crop_params.effective_fps of meta.json, 30 if missing; unreliable position on "
              "either side = not gated). A gate that removes every candidate is a miss.",
              f"- TAR at FAR 1%: only with at least {MIN_NEG_FOR_TAR} negatives, else n/a.",
              "- Every rate shows its n: scored queries for top-1 / top-3, positive / negative pairs for AUC, negatives for TAR.",
              "- Lost: any gap in the window (`lost_frames` of the problem history), as in v2.",
              "- Result on synthetic data only checks the pipeline; it is not a re-ID result.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def run(dataset: Path, templates: Path, out: Path, gate_radius: float = 100.0, gate_road: float = 3.0, topk: int = 5,
        sheets: bool = True, window: Optional[int] = None, gate_road_speed: float = 40.0) -> dict:
    """window: None = window_frames of each video's meta.json, else DEFAULT_WINDOW (the report says so)."""
    dataset, templates, out = Path(dataset), Path(templates), Path(out)
    check_out_dir(out)
    if (out / "report.md").exists():
        raise SystemExit(f"{out / 'report.md'} exists; give a new --out (nothing is overwritten)")
    tpl_files = {f.stem: (s, f) for s in SETS for f in sorted((templates / s).glob("*.npz"))}
    if not tpl_files:
        raise SystemExit(f"no templates (validation/*.npz, test/*.npz) in {templates}")
    ids = sorted(p.parent.name for p in dataset.glob("videos/*/meta.json"))
    out.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    per_video: List[dict] = []
    evaluated, skipped, windows = [], [], set()
    sheet_info: Dict[str, dict] = {}
    n_problems = n_no_frame = n_with_problems_key = 0
    ev_probs: List[dict] = []
    fallback = False
    for vid in ids:
        if vid not in tpl_files:   # only the problem list is needed to name the skipped videos
            meta = json.loads((dataset / "videos" / vid / "meta.json").read_text(encoding="utf-8"))
            n_with_problems_key += "problems" in meta
            if any(p["type"] in EVENT_TYPES for p in meta.get("problems", [])):
                skipped.append(vid)
            continue
        split_name, tfile = tpl_files[vid]
        meta, crops, emb = load_video(dataset, vid, tfile, f"{split_name}/{vid}")
        n_with_problems_key += "problems" in meta
        ev_probs += [p for p in meta.get("problems", []) if p["type"] in EVENT_TYPES and p.get("frame") is not None]
        w = window if window is not None else meta.get("window_frames")
        fallback |= w is None
        w = DEFAULT_WINDOW if w is None else int(w)
        windows.add(w)
        fps = float((meta.get("crop_params") or {}).get("effective_fps") or DEFAULT_FPS)
        items, no_frame = evaluate_video(vid, meta, crops, emb, gate_radius, gate_road, gate_road_speed, w, fps)
        vrows = [q.row for _, qs in items for q in qs]
        for r in vrows:
            r["set"] = split_name
        rows += vrows
        evaluated.append(vid)
        n_problems += len(items)
        n_no_frame += len(no_frame)
        per_video.append({"video_id": vid, "set": split_name, "n_problems": len(items), "n_problems_no_frame": len(no_frame),
                          **flat("", metrics(vrows))})
        if sheets and items:
            try:
                write_sheets(out, vid, items, topk)
                sheet_info[vid] = {"n": len(items), "dropped": 0}
            except SHEET_ERRORS as e:
                sheet_info[vid] = {"n": 0, "dropped": 0, "error": str(e)}
                print(f"[events] WARNING {vid}: sheets not written: {e}", file=sys.stderr, flush=True)
        del meta, crops, emb, items
    if not n_with_problems_key:
        raise SystemExit(f"{dataset} has no `problems` in its meta.json: build it with the track dataset v2 (docs/FULL_EVAL.md section 3)")
    res = {"overall": metrics(rows), "scopes": {sc: metrics(rows, sc) for sc in SCOPES}, "breakdowns": breakdowns(rows),
           "windows": sorted(windows), "videos_evaluated": evaluated, "videos_skipped": skipped,
           "n_problems": n_problems, "n_no_frame": n_no_frame, "event_check_line": event_check.no_change_line(ev_probs),
           "sheets": {"enabled": sheets, "off_reason": "`--no-sheets`", "dir": "sheets", "n": sum(x["n"] for x in sheet_info.values()),
                      "dropped": 0, "videos": sheet_info}}
    for name, m in [(f"TOTAL {k}", m) for k, m in res["breakdowns"]["set"].items()] + [("TOTAL", res["overall"])]:
        per_video.append({"video_id": name, **flat("", m)})
    cfg = {"window": "/".join(map(str, sorted(windows))) or str(DEFAULT_WINDOW),
           "window_source": "override" if window is not None else "fallback" if fallback or not windows else "meta",
           "dataset": str(dataset.resolve()), "templates": str(templates.resolve()), "gate_radius_px": gate_radius,
           "gate_road_m": gate_road, "gate_road_speed_mps": gate_road_speed, "topk": topk, "sheets": sheets,
           "variants": list(VARIANTS), "gate_settings": list(SETTINGS), "gallery_scopes": list(SCOPES),
           "headline_scope": "minus_own", "manifest_sha256": sha256_file(templates / "manifest.json"),
           "meta_sha256": meta_digest(dataset), "n_videos_evaluated": len(evaluated), "n_videos_skipped": len(skipped)}
    write_report(out, res, cfg)
    fields = [k for k in rows[0] if not k.startswith("_")] if rows else list(new_row("", {"problem_id": "", "type": "", "frame": None}, 0))
    with open(out / "event_results.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(out / "per_video.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_video[0]), restval="")
        w.writeheader()
        w.writerows(per_video)
    (out / "metrics.json").write_text(json.dumps(clean(res), indent=2, default=float), encoding="utf-8")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return clean(res)


def headline(r: dict) -> str:
    """The numbers of the final line of event_eval and full_eval: scope minus_own."""
    m = r["overall"]
    s, mr = m["settings"]["none"], m["settings"]["motion_road"]
    return (f"scope=minus_own queries={m['n_queries']} scored={m['n_scored']} top1_mean_none={s['top1_mean']} "
            f"top1_mean_motion_road={mr['top1_mean']} pair_auc={s['auc']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="problem_extractor.event_eval")
    ap.add_argument("--dataset", required=True, type=Path, help="<out_dir>/track_set")
    ap.add_argument("--templates", required=True, type=Path, help="<work>/templates/<model>__<preproc>")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--gate-radius-px", type=float, default=100.0, help="motion gate")
    ap.add_argument("--gate-road-m", type=float, default=3.0, help="road gate: base distance (m)")
    ap.add_argument("--gate-road-speed-mps", type=float, default=40.0,
                    help="road gate: allowed speed (m/s), added as speed * (T - last query frame) / fps")
    ap.add_argument("--window", type=int, default=None,
                    help="history window in frames (default: window_frames of meta.json; 60 if it has none, the report says so)")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--no-sheets", action="store_true")
    a = ap.parse_args(argv)
    r = run(a.dataset, a.templates, a.out, a.gate_radius_px, a.gate_road_m, a.topk, not a.no_sheets, a.window, a.gate_road_speed_mps)
    print(no_sheets_line(r["sheets"]) or f"sheets: {r['sheets']['n']} in {a.out / 'sheets'}")
    print(f"{headline(r)} out={a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
