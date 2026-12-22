"""Problem list per video (spec: docs/PROBLEM_PIPELINE.md section 2).

A problem is one of: swap (event frame = first frame with the new GT label; the swaps file lists two entries per event, the last
frame with the old label and the first with the new one, see docs/PROBLEM_REID_V2.md section 6 item 0), switch (event frame = first
frame of h2), miss_cov / miss_init / miss_ss (one per missed GT id), precision (one per false hypothesis id). Problems are built from
the parsed eval outputs and the tracking file.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from .parsers import Pred, parse_associations, parse_switches, parse_swaps, parse_track_summary

PROBLEMS_VERSION = 2   # 1 = one swap problem per swaps-file entry (frame = that entry); 2 = one per (last old, first new) pair
NOTE_LONE = "lone swap entry (it may be the last old frame or the new-label frame; event frame may be 1 early)"
NOTE_OLD_BEFORE_0 = "last old frame is before frame 0 (frame_base): set to null"
TYPE_ORDER = ["swap", "switch", "miss_cov", "miss_init", "miss_ss", "precision"]
TrackBoxes = Dict[int, Dict[int, Pred]]


def switch_check(k_gt: int, h1: int, h2: int, h2g: Dict[int, Set[int]]) -> dict:
    """Log record for one switch: the GT ids of h1 and h2 from list_associations, and whether the switch's K is among them.
    Logged only; neither the frame nor the labels change because of it."""
    g1, g2 = sorted(h2g.get(h1, set())), sorted(h2g.get(h2, set()))
    return {"switch_gt": k_gt, "h1": h1, "gt_h1": g1, "h2": h2, "gt_h2": g2,
            "mismatch": k_gt not in g1 and k_gt not in g2}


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
        info["switch_mismatches"] = []
        seen = set()
        for k_gt, h1, h2 in events:  # K is a ground-truth id (annotation numbering), not a frame: never shifted
            if (k_gt, h1, h2) in seen:
                continue
            seen.add((k_gt, h1, h2))
            starts = sorted(tracking.get(h2, {}))  # the tracker starts h2 at the event: T = its first frame
            frame = starts[0] if starts else None
            rec = {"type": "switch", "frame": frame, "hypo_ids": [h1, h2], "gt_ids": [k_gt],
                   "boxes": boxes_at_event([h1, h2], frame, tracking) if frame is not None else []}
            if frame is None:
                rec["note"] = f"switch hypo {h2} has no box"
            check = switch_check(k_gt, h1, h2, h2g)
            check["frame"] = frame
            if check["mismatch"]:
                info["switch_mismatches"].append(check)
            records.append(rec)

    if swap_text is not None:
        by_hypo: Dict[int, List[int]] = {}
        for frame, h in parse_swaps(swap_text):
            by_hypo.setdefault(h, []).append(frame)
        for h, frames in sorted(by_hypo.items()):
            frames = sorted(f - frame_base for f in frames)
            tracked = sorted(tracking.get(h, {}))
            gt = sorted(h2g.get(h, set()))
            i, prev_b = 0, None
            while i < len(frames):
                # a pairs with the next entry b only when the hypothesis has no tracked frame strictly between them (b is its next
                # frame; a hypothesis without boxes there pairs as listed); else a is a lone entry and the pairing goes on from the next entry, so one missing entry shifts nothing.
                # A lone entry on the tracked frame right after the previous pair's b is the b of a one-frame label (b was also the
                # a of the next pair; the parser deduplicates the repeated frame): paired with that b.
                a = frames[i]
                paired = i + 1 < len(frames) and not any(a < f < frames[i + 1] for f in tracked)
                if not paired and prev_b is not None and a == next((f for f in tracked if f > prev_b), None):
                    a, b, paired, i = prev_b, a, True, i + 1
                else:
                    b = frames[i + 1] if paired else a
                    i += 2 if paired else 1
                prev_b = b if paired else None
                if b < 0:
                    info["warnings"].append(f"swap of hypo {h} dropped (frame before 0 with frame_base={frame_base})")
                    continue
                note = None if paired else NOTE_LONE
                last_old = a if paired else None
                if paired and a < 0:
                    last_old, note = None, NOTE_OLD_BEFORE_0
                    info["warnings"].append(f"swap of hypo {h} at frame {b}: last old frame {a} is before 0 (frame_base={frame_base}), set to null")
                if not paired:
                    info["warnings"].append(f"swap of hypo {h}: lone entry at frame {b} ({NOTE_LONE})")
                boxes = boxes_at_event([h], b, tracking)
                if last_old is not None:
                    boxes += [{**e, "which": "last_old"} for e in boxes_at_event([h], last_old, tracking)]
                rec = {"type": "swap", "frame": b, "last_old_frame": last_old, "hypo_ids": [h], "gt_ids": gt, "boxes": boxes}
                if note:
                    rec["note"] = note
                records.append(rec)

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
        item = {"problem_id": f"{video_id}_{r['type']}_{counters[r['type']]}", "type": r["type"],
                "frame": r["frame"], "hypo_ids": r["hypo_ids"], "gt_ids": r["gt_ids"], "boxes": r["boxes"],
                "problems_version": PROBLEMS_VERSION}
        if r["type"] == "swap":
            item["last_old_frame"] = r.get("last_old_frame")
        if "note" in r:
            item["note"] = r["note"]
        out.append(item)
    return out
