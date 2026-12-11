"""Problem list per video (spec: docs/PROBLEM_PIPELINE.md section 2).

A problem is one of: swap, switch (event frame), miss_cov / miss_init / miss_ss (one per missed GT id),
precision (one per false hypothesis id). Problems are built from the parsed eval outputs and the tracking file.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from .parsers import Pred, parse_associations, parse_switches, parse_swaps, parse_track_summary

TYPE_ORDER = ["swap", "switch", "miss_cov", "miss_init", "miss_ss", "precision"]
TrackBoxes = Dict[int, Dict[int, Pred]]


def gt_of_switch(h1: int, h2: int, h2g: Dict[int, Set[int]]) -> List[int]:
    """GT of a switch: GT ids common to h1 and h2; else the unique GT of h1; else of h2; else [] (unknown)."""
    g1, g2 = h2g.get(h1, set()), h2g.get(h2, set())
    common = g1 & g2
    if common:
        return sorted(common)
    if len(g1) == 1:
        return sorted(g1)
    if len(g2) == 1:
        return sorted(g2)
    return []


def _box_entry(hypo: int, frame: int, track: TrackBoxes, which: Optional[str] = None) -> Optional[dict]:
    b = track.get(hypo, {}).get(frame)
    if b is None:
        return None
    e = {"hypo_id": hypo, "frame": frame, "box": [b.x, b.y, b.w, b.h]}
    if which is not None:
        e["which"] = which
    return e


def boxes_at_event(hypo_ids: List[int], frame: int, track: TrackBoxes) -> List[dict]:
    return [e for e in (_box_entry(h, frame, track) for h in hypo_ids) if e is not None]


def boxes_first_last(hypo_ids: List[int], track: TrackBoxes) -> List[dict]:
    out: List[dict] = []
    for h in hypo_ids:
        frames = sorted(track.get(h, {}))
        if not frames:
            continue
        out.append(_box_entry(h, frames[0], track, "first"))
        if frames[-1] != frames[0]:
            out.append(_box_entry(h, frames[-1], track, "last"))
    return out


def build_problems(video_id: str, assoc_text: Optional[str], switch_text: Optional[str], swap_text: Optional[str],
                   track_text: Optional[str], tracking: TrackBoxes, frame_base: int = 0) -> Tuple[List[dict], dict]:
    """Return (problem records without problem_id ordering applied, info dict with parse counts and warnings).

    Each record: {type, frame, hypo_ids, gt_ids, boxes}. Problem ids are assigned by `number_problems`.
    Event frames from the eval files are shifted by -frame_base (1 = the eval files are 1-based). Events that end up
    negative are dropped with a warning.
    """
    info: dict = {"bad_lines": {}, "warnings": []}
    h2g: Dict[int, Set[int]] = {}
    g2h: Dict[int, Set[int]] = {}
    if assoc_text is not None:
        h2g, g2h, bad = parse_associations(assoc_text)
        info["bad_lines"]["list_associations"] = bad
    records: List[dict] = []

    if switch_text is not None:
        events, bad = parse_switches(switch_text)
        info["bad_lines"]["significant_switchs"] = bad
        seen = set()
        for k, h1, h2 in events:
            k -= frame_base
            if k < 0:
                info["warnings"].append(f"switch at frame {k + frame_base} dropped (frame before 0 with frame_base={frame_base})")
                continue
            gt = gt_of_switch(h1, h2, h2g)
            key = (k, tuple(gt), h1, h2)
            if key in seen:
                continue
            seen.add(key)
            records.append({"type": "switch", "frame": k, "hypo_ids": [h1, h2], "gt_ids": gt,
                            "boxes": boxes_at_event([h1, h2], k, tracking)})

    if swap_text is not None:
        for frame, h in parse_swaps(swap_text):
            frame -= frame_base
            if frame < 0:
                info["warnings"].append(f"swap of hypo {h} dropped (frame before 0 with frame_base={frame_base})")
                continue
            gt = sorted(h2g.get(h, set()))
            records.append({"type": "swap", "frame": frame, "hypo_ids": [h], "gt_ids": gt,
                            "boxes": boxes_at_event([h], frame, tracking)})

    if track_text is not None:
        summ = parse_track_summary(track_text)
        if summ["missed_ss_count"] is not None and summ["missed_ss_count"] != len(summ["missed_ss"]):
            info["warnings"].append(f"missed_ss count line says {summ['missed_ss_count']} but list has {len(summ['missed_ss'])}")
        for key in ("missed_cov", "missed_init", "missed_ss"):
            for g in summ[key]:
                hyps = sorted(g2h.get(g, set()))
                records.append({"type": {"missed_cov": "miss_cov", "missed_init": "miss_init", "missed_ss": "miss_ss"}[key],
                                "frame": None, "hypo_ids": hyps, "gt_ids": [g],
                                "boxes": boxes_first_last(hyps, tracking)})
        for h in summ["precision"]:
            gts = sorted(h2g.get(h, set()))
            records.append({"type": "precision", "frame": None, "hypo_ids": [h], "gt_ids": gts,
                            "boxes": boxes_first_last([h], tracking)})
    return records, info


def number_problems(video_id: str, records: List[dict]) -> List[dict]:
    """Sort deterministically and assign problem_id = <video_id>_<type>_<n> (n counts from 1 within each type)."""
    def key(r):
        return (TYPE_ORDER.index(r["type"]), -1 if r["frame"] is None else r["frame"],
                tuple(r["hypo_ids"]), tuple(r["gt_ids"]))
    out, counters = [], {t: 0 for t in TYPE_ORDER}
    for r in sorted(records, key=key):
        counters[r["type"]] += 1
        out.append({"problem_id": f"{video_id}_{r['type']}_{counters[r['type']]}", "type": r["type"],
                    "frame": r["frame"], "hypo_ids": r["hypo_ids"], "gt_ids": r["gt_ids"], "boxes": r["boxes"]})
    return out
