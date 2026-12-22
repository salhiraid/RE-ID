"""What can re-ID correct, and what cannot (docs/FULL_EVAL.md section 4c.3): statistics, plots and example montages from the CSVs of a
recovery_eval output folder.

  python -m problem_extractor.correctability --recovery-out <dir> --dataset <out_dir>/track_set [--fused-variant fused2] [--no-plots]

Reads per_query.csv, per_problem.csv and gallery.csv, writes `correctability/` (correctability.csv, problem_outcomes.csv, plots/, examples/)
and returns the report section. `recovery_eval.run` calls `build` at its end (`--no-correctability` skips it).

Query outcome classes (variant v; the tracker's own assignment = the query's own hypothesis):
  both right (own correct, top-1 right) | corrected (own wrong or absent, top-1 right) | not corrected: wrong rank (a correct track is in the
  gallery, own wrong or absent, top-1 wrong; the rank of the correct track is kept) | harmed (own correct, top-1 wrong) | no candidate
  (not scored: `gt missing`, `identity not in history`, `identity only a minority in a track`).
Problem outcome (from the track-level queries of its involved hypotheses, scored ones): no candidate (none is scored) | no tracker error
(every scored query is own correct and stays right) | harmed (no tracker error, but the top-1 breaks a correct assignment) | fully / partly / not
correctable (all / some / none of the tracker errors are put right by the top-1). Upper bound = the share of problems with a correct track in the
gallery. `problem_outcome_rows` and `accuracy_summary` are pure python (no pandas): recovery_eval uses them for the report of every run.
With --direction history_query the queries are history tracks and the gallery is the post-event tracks (docs/FULL_EVAL.md 4d).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import yaml

try:
    import pandas as pd
except ImportError:   # the module (and recovery_eval) stays importable; build() and recovery_eval say what is missing
    pd = None

from . import reid_problem  # noqa: F401  (puts the eval kit on sys.path)
from .event_eval import EVENT_TYPES, KP_BINS, kp_bin, table
from .lag_sheets import text_item
from .reid_problem import pct

OUTCOMES = ("both right", "corrected", "not corrected: wrong rank", "harmed", "no candidate")
REASON_POST = "identity not in post-event crops"       # history_query: the query's identity has no crop in the post-event window
REASONS = ("gt missing", "identity not in history", REASON_POST, "identity only a minority in a track")
GALLERY_REASON = {"post_query": "identity not in history", "history_query": REASON_POST}
PROBLEM_OUTCOMES = ("no tracker error", "harmed", "fully correctable", "partly correctable", "not correctable", "no candidate")
OUTCOME_COLS = ["video", "problem_id", "type", "set", "n_queries", "n_scored", "errors", "fixed", "harmed", "outcome", "reason"]
MISSING_PANDAS = "correctability needs pandas (listed in requirements.txt): pip install pandas"
MIN_N = 10                         # a factor bin with fewer tracker errors than this has no rate
# one colour per outcome class everywhere (skill palette: blue, green, violet, red; grey = no candidate)
COLOUR = {"both right": "#257de0", "corrected": "#008a17", "not corrected: wrong rank": "#6a4ce2", "harmed": "#ec4647", "no candidate": "#b9b8b2",
          "no tracker error": "#257de0", "fully correctable": "#008a17", "partly correctable": "#f2a600", "not correctable": "#6a4ce2"}   # "harmed" is red for queries and problems
VARIANT_COLOUR = {"reid": "#257de0", "dist": "#f47230", "fused": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e5e0"
STR_COLS = ["video", "problem_id", "query_gt", "gt", "no_candidate_reason", "own_status", "top1_identity", "identity", "verdict", "set", "type",
            "query_crop_uid", "last_crop_uid"]


def read_csv(path: Path) -> pd.DataFrame:
    head = pd.read_csv(path, nrows=0).columns
    return pd.read_csv(path, dtype={c: str for c in STR_COLS if c in head})


def classify(df: pd.DataFrame, v: str) -> pd.Series:
    scored, own_ok, top_ok = df["scored"] == 1, df["own_status"] == "own_correct", df[f"top1_correct_{v}"] == 1
    return pd.Series(np.select([~scored, own_ok & top_ok, ~own_ok & top_ok, own_ok & ~top_ok], ["no candidate", "both right", "corrected", "harmed"],
                               "not corrected: wrong rank"), index=df.index)


def counts(oc: pd.Series, reason: pd.Series) -> dict:
    n = {o: int((oc == o).sum()) for o in OUTCOMES}
    n.update({r: int(((oc == "no candidate") & (reason == r)).sum()) for r in REASONS})
    err = n["corrected"] + n["not corrected: wrong rank"]
    n.update({"n_queries": len(oc), "tracker_errors": err, "corrected_rate": n["corrected"] / err if err else None,
              "not_corrected_rate": n["not corrected: wrong rank"] / err if err else None})
    return n


def problem_class(n_scored: int, errors: int, fixed: int, harmed: int) -> str:
    """Outcome of a problem from its scored track-level queries: errors = tracker wrong or absent, fixed = of them right after re-ID top-1,
    harmed = tracker right and re-ID top-1 wrong."""
    if n_scored == 0:
        return "no candidate"
    if errors == 0:
        return "harmed" if harmed else "no tracker error"
    return "fully correctable" if fixed == errors else "partly correctable" if fixed else "not correctable"


def _num(x) -> Optional[float]:
    return None if x is None or x != x else float(x)


def problem_reason(g: List[dict], v: str, outcome: str, errors: int, fixed: int, harmed: int) -> str:
    """One line saying why a problem has its outcome (rank = rank of the first correct track of an unfixed tracker error)."""
    plural = lambda n, w: f"{n} {w}" + ("" if n == 1 else "s")
    sc = [r for r in g if r["scored"] == 1]
    ranks = sorted(int(x) for r in sc if r["own_status"] != "own_correct" and r.get(f"top1_correct_{v}") != 1 and (x := _num(r.get(f"rank_{v}"))) is not None)
    at_rank = f" (correct track at rank {', '.join(map(str, ranks))})" if ranks else ""
    text = {"no candidate": "no scored query: " + (", ".join(sorted({r["no_candidate_reason"] for r in g if isinstance(r.get("no_candidate_reason"), str)})) or "-"),
            "no tracker error": "tracker right, re-ID top-1 right", "harmed": f"tracker right, re-ID top-1 wrong for {plural(harmed, 'query')}",
            "fully correctable": f"re-ID top-1 right for all {plural(errors, 'tracker error')}",
            "partly correctable": f"re-ID top-1 right for {fixed} of {plural(errors, 'tracker error')}, wrong for the rest{at_rank}",
            "not correctable": f"re-ID top-1 wrong for {plural(errors, 'tracker error')}{at_rank}"}[outcome]
    return text + (f"; also harmed {plural(harmed, 'query')}" if harmed and outcome not in ("harmed", "no candidate") else "")


def problem_outcome_rows(rows: Sequence[dict], v: str) -> List[dict]:
    """One row per (video, problem_id) from the track-level query rows (per_problem.csv rows: video, problem_id, type, set, scored, own_status,
    top1_correct_<v>, rank_<v>, no_candidate_reason): n_queries, n_scored, errors, fixed, harmed, outcome, reason."""
    groups: Dict[tuple, List[dict]] = {}
    for r in rows:
        groups.setdefault((r["video"], r["problem_id"]), []).append(r)
    out = []
    for (video, pid), g in sorted(groups.items()):
        sc = [r for r in g if r["scored"] == 1]
        err = [r for r in sc if r["own_status"] != "own_correct"]
        fixed = sum(r.get(f"top1_correct_{v}") == 1 for r in err)
        harmed = sum(r["own_status"] == "own_correct" and r.get(f"top1_correct_{v}") != 1 for r in sc)
        oc = problem_class(len(sc), len(err), fixed, harmed)
        out.append({"video": video, "problem_id": pid, "type": g[0]["type"], "set": g[0]["set"], "n_queries": len(g), "n_scored": len(sc),
                    "errors": len(err), "fixed": int(fixed), "harmed": int(harmed), "outcome": oc,
                    "reason": problem_reason(g, v, oc, len(err), int(fixed), int(harmed))})
    return out


def accuracy_summary(rows: Sequence[dict]) -> dict:
    """Accuracy of the correction over problem outcome rows: {scope: {type: counts}}, scope all / test videos, type swap / switch / both. `upper_bound` =
    share of problems with a correct track in the gallery (a scored track-level query), `achieved` = fully corrected / problems with a tracker error
    and a candidate (fully + partly + not corrected), `achieved_incl_partly` counts the partly corrected too."""
    out = {}
    for scope, sel in (("all", lambda r: True), ("test", lambda r: r["set"] == "test")):
        out[scope] = {}
        for ty in (*EVENT_TYPES, "both"):
            rs = [r for r in rows if sel(r) and (ty == "both" or r["type"] == ty)]
            c = Counter(r["outcome"] for r in rs)
            n_err = c["fully correctable"] + c["partly correctable"] + c["not correctable"]
            out[scope][ty] = {"problems": len(rs), **{o: c[o] for o in PROBLEM_OUTCOMES}, "with_harmed_query": sum(r["harmed"] > 0 for r in rs),
                              "with_tracker_error": n_err, "upper_bound": (len(rs) - c["no candidate"]) / len(rs) if rs else None,
                              "achieved": c["fully correctable"] / n_err if n_err else None,
                              "achieved_incl_partly": (c["fully correctable"] + c["partly correctable"]) / n_err if n_err else None}
    return out


def problem_outcomes(pp: pd.DataFrame, v: str) -> pd.DataFrame:
    """One row per (video, problem_id) with track-level queries (`problem_outcome_rows` on the rows of per_problem.csv)."""
    return pd.DataFrame(problem_outcome_rows(pp.to_dict("records"), v), columns=OUTCOME_COLS)


def edges_q(x: pd.Series) -> List[float]:
    return sorted({int(round(float(e))) for e in np.quantile(x.dropna(), [.25, .5, .75])}) if x.notna().any() else []


def bin_series(x: pd.Series, edges: Sequence[float]) -> pd.Categorical:
    """[a, b) bins named `<e0`, `e0-e1`, ..., `>=en`; a missing value is `unknown`."""
    names = [f"<{edges[0]:g}"] + [f"{a:g} to {b:g}" for a, b in zip(edges, edges[1:])] + [f">={edges[-1]:g}"] if len(edges) else ["all"]
    v = x.to_numpy(float)
    lab = np.where(np.isnan(v), "unknown", np.array(names)[np.digitize(np.nan_to_num(v), edges) if len(edges) else 0])
    return pd.Categorical(lab, categories=names + ["unknown"], ordered=True)


def factor_bins(df: pd.DataFrame) -> Dict[str, pd.Categorical]:
    """The factors of a query row binned (edges from the scored queries: fixed for distance, gap, d_px and margin; quartiles for the others)."""
    sc = df[df["scored"] == 1]
    occ = df["occluded"].map({1: "occluded", 0: "not occluded"}).fillna("unknown")
    kp = [kp_bin(None if pd.isna(n) else int(n)) for n in df["n_visible"]]
    return {"box height (px)": bin_series(df["box_h"], edges_q(sc["box_h"])),
            "camera distance (m)": bin_series(df["distance_m"], [20, 40]),
            "gap to the correct track (frames)": bin_series(df["gap_correct"], [3, 6, 11, 31]),
            "gallery tracks (crowding)": bin_series(df["n_gallery"], edges_q(sc["n_gallery"])),
            "visible keypoints": pd.Categorical(kp, categories=[k for k in KP_BINS if k in set(kp)], ordered=True),
            "occlusion (annotation)": pd.Categorical(occ, categories=["not occluded", "occluded", "unknown"], ordered=True),
            "d_px to the correct track (px)": bin_series(df["d_px_correct"], [25, 50, 100, 200]),
            "cosine margin (best correct - best wrong)": bin_series(df["cos_margin"], [-0.2, -0.1, 0, 0.1, 0.2])}


def tidy_rows(df: pd.DataFrame, tag: str, oc: pd.Series) -> List[dict]:
    """correctability.csv rows: outcome counts per type / set / video and per bin of each factor (scored queries; rates over tracker errors)."""
    rows = []
    add = lambda grouping, group, mask, masked=False: rows.append({"variant": tag, "grouping": grouping, "group": group, **{
        k: (None if masked and k.endswith("_rate") else v) for k, v in counts(oc[mask], df.loc[mask, "no_candidate_reason"]).items()}, "masked": int(masked)})
    add("all", "all", df.index == df.index)
    for col in ("type", "set", "video"):
        for g in sorted(df[col].unique()):
            add(col, g, df[col] == g)
    scored = df["scored"] == 1
    for name, bins in factor_bins(df).items():
        for b in bins.categories:
            m = scored & (bins == b)
            if m.any():
                add(f"factor: {name}", b, m, masked=counts(oc[m], df.loc[m, "no_candidate_reason"])["tracker_errors"] < MIN_N)
    return rows


# ---------------------------------------------------------------- plots

def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b9b8b2")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8)


def stack(ax, groups: Dict[str, pd.Series], title: str, rotate: int = 0) -> None:
    """Stacked bars of the outcome shares per group, n over each bar."""
    bottom = np.zeros(len(groups))
    names = list(groups)
    for o in OUTCOMES:
        share = np.array([(g == o).mean() if len(g) else 0 for g in groups.values()])
        ax.bar(names, share, bottom=bottom, color=COLOUR[o], label=o, edgecolor="white", linewidth=0.8)
        for i, s in enumerate(share):
            if s >= 0.07:
                ax.text(i, bottom[i] + s / 2, f"{s:.0%}", ha="center", va="center", fontsize=7, color="white" if o != "no candidate" else INK)
        bottom += share
    for i, g in enumerate(groups.values()):
        ax.text(i, 1.01, f"n={len(g)}", ha="center", fontsize=7, color=INK2)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("share of query crops", fontsize=8)
    ax.set_title(title, fontsize=9, color=INK2)
    ax.tick_params(axis="x", labelrotation=rotate, labelsize=8)
    style(ax)


def make_plots(out: Path, df: pd.DataFrame, pp: pd.DataFrame, oc: Dict[str, pd.Series], tag_variant: Dict[str, str], upper: Dict[str, dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pdir = out / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    for tag, v in tag_variant.items():
        o = oc[tag]
        label = {"reid": "cosine re-ID (mean)", "fused": f"fused ({v})"}.get(tag, tag)
        # (1) outcomes per type / set and per video
        vids = sorted(df["video"].unique())
        fig, axes = plt.subplots(1, 2, figsize=(max(9, 0.45 * len(vids) + 6), 4.4), gridspec_kw={"width_ratios": [1, max(1.5, len(vids) / 4)]})
        stack(axes[0], {**{t: o[df["type"] == t] for t in EVENT_TYPES}, "both": o, **{s: o[df["set"] == s] for s in sorted(df["set"].unique())}},
              f"Query outcomes per type and set - {label}", 30)
        stack(axes[1], {vid: o[df["video"] == vid] for vid in vids}, "per video", 45 if len(vids) > 4 else 0)
        axes[1].legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.tight_layout()
        fig.savefig(pdir / f"outcomes_by_type_video_{tag}.png", dpi=120)
        plt.close(fig)
        # (2) problem outcomes and the upper bound
        po = problem_outcomes(pp, v)
        groups = {t: po[po["type"] == t] for t in EVENT_TYPES}
        groups["both"] = po
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        bottom = np.zeros(len(groups))
        for name in PROBLEM_OUTCOMES:
            share = np.array([(g["outcome"] == name).mean() if len(g) else 0 for g in groups.values()])
            ax.bar(list(groups), share, bottom=bottom, color=COLOUR[name], label=name, edgecolor="white", linewidth=0.8)
            for i, s in enumerate(share):
                if s >= 0.07:
                    ax.text(i, bottom[i] + s / 2, f"{s:.0%}", ha="center", va="center", fontsize=7, color="white" if name != "no candidate" else INK)
            bottom += share
        for i, (t, g) in enumerate(groups.items()):
            ub = upper[tag][t]
            ax.text(i, 1.01, f"n={len(g)}", ha="center", fontsize=7, color=INK2)
            if ub is not None:
                ax.plot([i - 0.42, i + 0.42], [ub, ub], color=INK, ls="--", lw=1.4)
        ax.plot([], [], color=INK, ls="--", label="upper bound: correct track in the gallery")
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("share of problems", fontsize=8)
        ax.set_title(f"Problem outcomes - {label}", fontsize=9, color=INK2)
        ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
        style(ax)
        fig.tight_layout()
        fig.savefig(pdir / f"problem_outcomes_{tag}.png", dpi=120)
        plt.close(fig)
        # (3) corrected rate against every factor
        sc = df["scored"] == 1
        err = sc & (df["own_status"] != "own_correct")
        bins = factor_bins(df)
        fig, axes = plt.subplots(2, 4, figsize=(15, 7))
        for ax, (name, b) in zip(axes.ravel(), bins.items()):
            cats = [c for c in b.categories if (err & (b == c)).any() or c != "unknown"]
            n = [int((err & (b == c)).sum()) for c in cats]
            rate = [float((o[err & (b == c)] == "corrected").mean()) if (err & (b == c)).sum() >= MIN_N else np.nan for c in cats]
            ax.bar(range(len(cats)), [0 if np.isnan(r) else r for r in rate], color=COLOUR["corrected"], edgecolor="white")
            for i, (r, k) in enumerate(zip(rate, n)):
                ax.text(i, (0 if np.isnan(r) else r) + 0.02, f"n={k}" + ("\nn<10" if np.isnan(r) and k else "" if np.isnan(r) else f"\n{r:.0%}"),
                        ha="center", fontsize=6.5, color=INK2)
            ax.set_xticks(range(len(cats)))
            ax.set_xticklabels(cats, rotation=35, ha="right", fontsize=7)
            ax.set_ylim(0, 1.15)
            ax.set_xlabel(name, fontsize=8)
            ax.set_ylabel("corrected / tracker errors", fontsize=8)
            style(ax)
        fig.suptitle(f"Share of tracker errors that re-ID corrects, by factor - {label} (bins with fewer than {MIN_N} errors have no bar)", fontsize=9, color=INK2)
        fig.tight_layout()
        fig.savefig(pdir / f"rate_by_factor_{tag}.png", dpi=120)
        plt.close(fig)
        # (4) cosine margin against the pixel distance to the correct track
        s = df[sc & df["cos_margin"].notna() & df["d_px_correct"].notna()]
        fig, ax = plt.subplots(figsize=(6.6, 4.6))
        for name, marker in zip(("both right", "corrected", "not corrected: wrong rank", "harmed"), "osD^"):
            m = s[o[s.index] == name]
            ax.scatter(m["d_px_correct"], m["cos_margin"], s=14, alpha=0.6, marker=marker, color=COLOUR[name], label=f"{name} (n={len(m)})", linewidths=0)
        ax.axhline(0, color=INK, lw=1)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlabel("d_px to the correct track (px, symlog)", fontsize=8)
        ax.set_ylabel("cosine margin: best correct - best wrong", fontsize=8)
        ax.set_title(f"Margin against distance, outcome of {label}", fontsize=9, color=INK2)
        ax.legend(fontsize=7, frameon=False)
        style(ax)
        fig.tight_layout()
        fig.savefig(pdir / f"margin_vs_distance_{tag}.png", dpi=120)
        plt.close(fig)
        # (5) rank of the correct track for the queries that are not corrected
        nc = df[(o == "not corrected: wrong rank")][f"rank_{v}"].dropna().astype(int)
        fig, ax = plt.subplots(figsize=(5.4, 3.8))
        ranks = np.minimum(nc.to_numpy(), 10)
        ax.bar(range(2, 11), [int((ranks == r).sum()) for r in range(2, 11)], color=COLOUR["not corrected: wrong rank"], edgecolor="white")
        ax.set_xticks(range(2, 11))
        ax.set_xticklabels([str(r) for r in range(2, 10)] + [">=10"], fontsize=8)
        ax.set_xlabel("rank of the first correct track", fontsize=8)
        ax.set_ylabel("not corrected queries", fontsize=8)
        ax.set_title(f"Where the correct track ranks when top-1 is wrong - {label} (n={len(nc)})", fontsize=8.5, color=INK2)
        style(ax)
        fig.tight_layout()
        fig.savefig(pdir / f"rank_of_correct_{tag}.png", dpi=120)
        plt.close(fig)
        # (6) tracker status x re-ID outcome
        stat = ["own_correct", "own_wrong", "own_absent"]
        cols = ["top-1 correct", "top-1 wrong", "not scored"]
        mat = np.array([[int(((df["own_status"] == s_) & sc & (df[f"top1_correct_{v}"] == ok)).sum()) for ok in (1, 0)]
                        + [int(((df["own_status"] == s_) & ~sc).sum())] for s_ in stat])
        share = mat / np.maximum(mat.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{mat[i, j]}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=9, color="white" if share[i, j] > 0.55 else INK)
        ax.set_xticks(range(3))
        ax.set_xticklabels(cols, fontsize=8)
        ax.set_yticks(range(3))
        ax.set_yticklabels([f"{s_.replace('_', ' ')} (n={int(mat[i].sum())})" for i, s_ in enumerate(stat)], fontsize=8)
        ax.set_xlabel(f"re-ID outcome - {label}", fontsize=8)
        ax.set_ylabel("tracker status of the query", fontsize=8)
        ax.set_title("Counts and row percentages (query crops)", fontsize=9, color=INK2)
        fig.tight_layout()
        fig.savefig(pdir / f"status_vs_outcome_{tag}.png", dpi=120)
        plt.close(fig)
    # (7) the same outcomes for reid / dist / fused
    if "dist" in oc:
        fig, ax = plt.subplots(figsize=(8.2, 4.2))
        names = list(oc)
        w = 0.8 / len(names)
        for k, name in enumerate(names):
            share = [float((oc[name] == o).mean()) for o in OUTCOMES]
            ax.bar(np.arange(len(OUTCOMES)) + (k - (len(names) - 1) / 2) * w, share, w, color=VARIANT_COLOUR[name], label=f"{name} (n={len(oc[name])})", edgecolor="white")
            for i, sh in enumerate(share):
                ax.text(i + (k - (len(names) - 1) / 2) * w, sh + 0.01, f"{sh:.0%}", ha="center", fontsize=6.5, color=INK2)
        ax.set_xticks(range(len(OUTCOMES)))
        ax.set_xticklabels(OUTCOMES, fontsize=8)
        ax.set_ylabel("share of query crops", fontsize=8)
        ax.set_title("Outcomes by matching variant (reid = cosine, dist = pixel distance only, fused = lambda*)", fontsize=9, color=INK2)
        ax.legend(fontsize=8, frameon=False)
        style(ax)
        fig.tight_layout()
        fig.savefig(pdir / "outcomes_by_variant.png", dpi=120)
        plt.close(fig)


# ---------------------------------------------------------------- montages

TH, GAP, COLS, ROWS = 88, 10, 3, 8
CASE_W, CASE_H = 4 * (TH + GAP) + 14, 20 + TH + 4 * 12 + 14


def pick_cases(df: pd.DataFrame, k: int = 24) -> pd.DataFrame:
    """Up to k rows, deterministic: per video evenly spaced over its rows (by problem, frame, hypothesis), then round-robin over the videos."""
    per = []
    for _, g in df.sort_values(["video", "problem_id", "frame", "hypo"]).groupby("video", sort=True):
        per.append(g.iloc[np.unique(np.linspace(0, len(g) - 1, min(len(g), k)).round().astype(int))])
    out, r = [], 0
    while len(out) < k and any(r < len(g) for g in per):
        out += [g.iloc[r] for g in per if r < len(g)]
        r += 1
    return pd.DataFrame(out[:k])


def f2(x) -> str:
    return "-" if x is None or pd.isna(x) else f"{x:.2f}"


def px(x) -> str:
    return "" if x is None or pd.isna(x) else f" d={x:.0f}px"


def put(img, text: str, x: int, y: int, max_w: int, scale: float = 0.34) -> None:
    t = text_item(text, x, y, scale, (30, 30, 30), 1, max_w=max_w)
    cv2.putText(img, t["text"], (t["x"], t["y"]), cv2.FONT_HERSHEY_SIMPLEX, t["scale"], t["colour"], 1, cv2.LINE_AA)


def thumb(dataset: Path, uid) -> Optional[np.ndarray]:
    img = cv2.imread(str(dataset / "videos" / uid), cv2.IMREAD_COLOR) if isinstance(uid, str) else None
    return None if img is None else cv2.resize(img, (TH, TH), interpolation=cv2.INTER_AREA)


def case_tiles(r: pd.Series, gal: pd.DataFrame, v: str, direction: str = "post_query") -> List[dict]:
    """The four thumbnails of a case (query, tracker's own track, correct track, top-1) with their text lines (pure: no image access).
    history_query: the query is the last crop of a history track, the other three show the first crop of a post-event track."""
    track = lambda h: None if pd.isna(h) else gal.get((r["video"], r["problem_id"], int(h)))
    top_h = r[f"top1_hypo_{v}"]
    own, cor, top = (track(r["hypo"]) if r["own_status"] != "own_absent" else None), track(r["correct_hypo"]), track(top_h)
    sc_top = r[f"score_top1_{v}"]
    return [
        {"role": "query", "uid": r["query_crop_uid"], "l1": f"h={int(r['hypo'])} GT={r['query_gt'] if isinstance(r['query_gt'], str) else '-'}",
         "l2": f"frame {int(r['frame'])} (+{int(r['offset'])})" if direction == "post_query" else f"history ends f{int(r['frame'])}", "l3": ""},
        {"role": "tracker (own)", "uid": own and own["last_crop_uid"], "l1": f"h={int(r['hypo'])} GT={own['identity'] if own else '-'}" if own else "own absent",
         "l2": f"cos {f2(r['own_score'])}" if own else "no history crop", "l3": px(r["d_px_own"]).strip()},
        {"role": "correct", "uid": cor and cor["last_crop_uid"], "l1": f"h={int(r['correct_hypo'])} GT={cor['identity']}" if cor else "no correct track",
         "l2": f"cos {f2(r['cos_best_correct'])} rank {int(r[f'rank_{v}']) if not pd.isna(r[f'rank_{v}']) else '-'}" if cor else "", "l3": px(r["d_px_correct"]).strip() if cor else ""},
        {"role": "top-1", "uid": top and top["last_crop_uid"], "l1": f"h={int(top_h)} GT={top['identity']}" if top else "-",
         "l2": f"{'cos' if v == 'mean' else 'score'} {f2(sc_top)}", "l3": px(r[f"d_px_top1_{v}"]).strip()}]


def montage(rows: pd.DataFrame, gal: pd.DataFrame, dataset: Path, v: str, path: Path, title: str, direction: str = "post_query") -> int:
    """Up to 24 cases in COLS columns: caption (problem id, tracker status), then thumbnails query | tracker's own track | correct track | top-1, each with
    `h=<prediction id> GT=<id>`, its score and the pixel distance to the query box."""
    last = "last crop" if direction == "post_query" else "first post-event crop"
    n = len(rows)
    nrow = max(1, -(-n // COLS))
    canvas = np.full((26 + nrow * CASE_H, COLS * CASE_W, 3), 245, np.uint8)
    put(canvas, f"{title}  ({n} cases; each: query | tracker's own track ({last}) | correct track | re-ID top-1)", 6, 16, COLS * CASE_W - 12, 0.5)
    for i, (_, r) in enumerate(rows.iterrows()):
        x0, y0 = (i % COLS) * CASE_W + 6, 26 + (i // COLS) * CASE_H
        put(canvas, f"{r['problem_id']}  tracker {r['own_status'][4:]}", x0, y0 + 12, CASE_W - 12, 0.4)
        for k, t in enumerate(case_tiles(r, gal, v, direction)):
            x, y = x0 + k * (TH + GAP), y0 + 18
            img = thumb(dataset, t["uid"])
            canvas[y:y + TH, x:x + TH] = 200 if img is None else img
            cv2.rectangle(canvas, (x - 1, y - 1), (x + TH, y + TH), (60, 150, 40) if t["role"] == "correct" and img is not None else (90, 90, 90), 1)
            if img is None:
                put(canvas, "none", x + 4, y + TH // 2, TH - 8, 0.4)
            for j, key in enumerate(("l1", "l2", "l3")):
                put(canvas, t[key], x, y + TH + 12 + j * 12, TH + GAP - 2)
    if not cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise RuntimeError(f"cannot write {path}")
    return n


# ---------------------------------------------------------------- build

def summary_of(oc: pd.Series, reason: pd.Series) -> dict:
    c = counts(oc, reason)
    return {"both_right": c["both right"], "corrected": c["corrected"], "harmed": c["harmed"], "not_corrected": c["not corrected: wrong rank"],
            "no_candidate": c["no candidate"], "gt_missing": c["gt missing"], "identity_not_in_history": c["identity not in history"],
            "identity_not_in_post_event": c[REASON_POST],
            "identity_minority": c["identity only a minority in a track"], "tracker_errors": c["tracker_errors"], "n_queries": c["n_queries"]}


def build(out: Path, dataset: Path, head: str, fused: Optional[str], plots: bool = True, direction: str = "post_query") -> dict:
    """Write out/correctability/ for the variants head (`reid`), `dist` and fused (when given); returns {"summary", "lines"}."""
    if pd is None:
        raise RuntimeError(MISSING_PANDAS)
    out, dataset = Path(out), Path(dataset)
    cdir = out / "correctability"
    cdir.mkdir(parents=True, exist_ok=True)
    df, pp, gal = read_csv(out / "per_query.csv"), read_csv(out / "per_problem.csv"), read_csv(out / "gallery.csv")
    gal = {(r.video, r.problem_id, int(r.hypo)): {"last_crop_uid": getattr(r, "anchor_crop_uid", r.last_crop_uid),    # the crop shown: last (history) / first (post-event)
                                                  "identity": r.identity if isinstance(r.identity, str) else "-"} for r in gal.itertuples()}
    missing = [f"top1_correct_{v}" for v in (head, *(("dist", fused) if fused else ())) if f"top1_correct_{v}" not in df.columns]
    if missing:
        raise SystemExit(f"{out / 'per_query.csv'} has no column {', '.join(missing)}: the folder was written without that variant "
                         "(recovery_eval --no-distance-factor has no `dist` / `fused*`); drop --fused-variant or check its name")
    tag_variant = {"reid": head, **({"fused": fused} if fused else {})}
    oc = {tag: classify(df, v) for tag, v in tag_variant.items()}
    if fused:
        oc_all = {"reid": oc["reid"], "dist": classify(df, "dist"), "fused": oc["fused"]}
    rows, summary, prob, upper = [], {}, {}, {}
    for tag, v in tag_variant.items():
        rows += tidy_rows(df, tag, oc[tag])
        summary[tag] = summary_of(oc[tag], df["no_candidate_reason"])
        po = problem_outcomes(pp, v)
        po.insert(0, "variant", tag)
        prob[tag] = po
        upper[tag] = {t: (float((g["n_scored"] > 0).mean()) if len(g) else None) for t, g in [(t, po[po["type"] == t]) for t in EVENT_TYPES] + [("both", po)]}
    pd.DataFrame(rows).to_csv(cdir / "correctability.csv", index=False)
    pd.concat(prob.values()).to_csv(cdir / "problem_outcomes.csv", index=False)
    if plots:
        make_plots(cdir, df, pp, oc_all if fused else oc, tag_variant, upper)
        for tag, v in tag_variant.items():
            d = cdir / "examples" / ("fused" if tag == "fused" else "")
            d.mkdir(parents=True, exist_ok=True)
            for name, outcome in (("corrected", "corrected"), ("uncorrected_wrong_rank", "not corrected: wrong rank"), ("no_candidate", "no candidate"),
                                  ("harmed", "harmed")):
                montage(pick_cases(df[oc[tag] == outcome]), gal, dataset, v, d / f"{name}.jpg", f"{name} - {'fused' if tag == 'fused' else 'cosine re-ID'}",
                        direction)
    return {"summary": summary, "lines": report_lines(df, oc, prob, upper, summary, rows, plots, bool(fused), direction),
            "problem_outcomes": {tag: p.drop(columns="variant").to_dict("records") for tag, p in prob.items()}}


def report_lines(df: pd.DataFrame, oc: Dict[str, pd.Series], prob: Dict[str, pd.DataFrame], upper: Dict[str, dict], summary: dict, rows: List[dict],
                 plots: bool, has_fused: bool, direction: str = "post_query") -> List[str]:
    tidy = pd.DataFrame(rows)
    post = direction == "post_query"
    unit_, gal_reason = ("post-event crop" if post else "history track"), GALLERY_REASON[direction]
    L = ["## What can be corrected (`correctability/`)", "",
         f"Query outcome classes (per {unit_}; tracker = its own hypothesis): `both right`, `corrected` (tracker wrong or absent, top-1 right), "
         "`not corrected: wrong rank` (the correct track is in the gallery, top-1 wrong; the rank of the correct track is in `per_query.csv`), `harmed` "
         f"(tracker right, top-1 wrong), `no candidate` (not scored: `gt missing`; `{gal_reason}` = "
         + ("no window crop has the GT, a new vehicle" if post else "the query vehicle has no crop in the post-event window") +
         "; `identity only a minority in a track` = the GT is on some crops of the gallery but is the identity of no track, e.g. a mixed track). "
         "Rates among tracker errors = corrected / (corrected + not corrected). Rates of a factor bin are masked when the bin has fewer than "
         f"{MIN_N} tracker errors. Selection bias: the queries come only from error events (swap / switch problems). "
         "The cosine margin of the headline variant is positive exactly when its top-1 is right, so its bins only restate the outcome (the fused "
         "variant breaks that identity)." + (" The fused variant uses lambda* chosen on the validation videos: its rows over all videos are in-sample for "
                                              "lambda*, the `set` rows (test) are held out." if has_fused else ""), ""]
    for tag in oc:
        name = {"reid": "cosine re-ID (variant mean)", "fused": "fused (lambda*)"}[tag]
        L += [f"### Query outcomes: {name}", ""]
        t = tidy[(tidy["variant"] == tag) & tidy["grouping"].isin(["all", "type", "set", "video"])]
        L += table(["group", "queries", *OUTCOMES, "gt missing", gal_reason, "identity minority", "corrected rate (n errors)"],
                   [[g["group"], g["n_queries"], *(g[o] for o in OUTCOMES), g["gt missing"], g[gal_reason],
                     g["identity only a minority in a track"], f"{pct(g['corrected_rate'])} (n={g['tracker_errors']})"] for _, g in t.iterrows()])
        L += [""]
        po = prob[tag]
        rows_ = []
        for ty in (*EVENT_TYPES, "both"):
            g = po if ty == "both" else po[po["type"] == ty]
            ub = upper[tag][ty]
            rows_.append([ty, len(g), *((g["outcome"] == o).sum() for o in PROBLEM_OUTCOMES), "n/a" if ub is None else pct(ub)])
        L += [f"### Problem outcomes: {name}", "", "From the track-level queries (one per involved hypothesis, scored ones). `harmed` = no tracker error, but "
              "the top-1 breaks a correct assignment. `upper bound` = share of problems with a correct track in the gallery. Problems that were skipped "
              "(no gallery / no query) are not counted.", ""]
        L += table(["type", "problems", *PROBLEM_OUTCOMES, "upper bound"], rows_) + [""]
        fac = tidy[(tidy["variant"] == tag) & tidy["grouping"].str.startswith("factor")]
        L += [f"### Corrected rate by factor: {name}", ""]
        L += table(["factor", "bin", "scored", "tracker errors", "corrected", "not corrected", "corrected rate"],
                   [[g["grouping"][8:], g["group"], g["n_queries"] - g["no candidate"], g["tracker_errors"], g["corrected"], g["not corrected: wrong rank"],
                     "masked (n<%d)" % MIN_N if g["masked"] else pct(g["corrected_rate"])] for _, g in fac.iterrows()]) + [""]
    if plots:
        L += ["Plots (`correctability/plots/`, suffix `_reid` / `_fused`): `outcomes_by_type_video`, `problem_outcomes`, `rate_by_factor`, `margin_vs_distance`, "
              "`rank_of_correct`, `status_vs_outcome`" + (", `outcomes_by_variant`" if has_fused else "") + ". Example montages: "
              "[corrected](correctability/examples/corrected.jpg), [not corrected, wrong rank](correctability/examples/uncorrected_wrong_rank.jpg), "
              "[no candidate](correctability/examples/no_candidate.jpg), [harmed](correctability/examples/harmed.jpg)"
              + (" (and the same for the fused variant in `correctability/examples/fused/`)." if has_fused else "."), ""]
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="problem_extractor.correctability", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recovery-out", required=True, type=Path, help="a finished recovery_eval output folder (per_query.csv, per_problem.csv, gallery.csv)")
    ap.add_argument("--dataset", required=True, type=Path, help="<out_dir>/track_set (crop images for the montages)")
    ap.add_argument("--head", default="mean")
    ap.add_argument("--fused-variant", default=None, help="e.g. fused2: the fused variant to analyse next to the headline one")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--direction", choices=sorted(GALLERY_REASON), default=None, help="default: the direction in <recovery-out>/config.yaml, else post_query")
    a = ap.parse_args(argv)
    cfg_file = a.recovery_out / "config.yaml"
    direction = a.direction or (yaml.safe_load(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}).get("direction", "post_query")
    r = build(a.recovery_out, a.dataset, a.head, a.fused_variant, not a.no_plots, direction)
    print("\n".join(r["lines"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
