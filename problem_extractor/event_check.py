"""Event validation from the GT labels (docs/FULL_EVAL.md section 3.2): does the GT label really change at a swap's T?

event_check of a problem (meta.json of the track set, swap / switch with a frame):
  swap:   label_before = label of the last labelled box of the hypothesis before T, label_after = label of the first labelled
          box at / after T (boxes of the tracking file: the label is the annotation id by IoU, so boxes without a crop count too);
          status label_change | no_change | unlabelled
  switch: label_h1_before (last labelled box of h1 before T), label_h2_after (first labelled box of h2 at / after T);
          status same_gt | different_gt | unlabelled (informational: the switch's T is the start of h2, the GT can be the same)
Pure functions on dicts; the evaluations only read the counts and the ids of the swaps without a label change.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

Crops = Sequence[Tuple[int, Optional[str]]]   # (frame, identity_id) sorted by frame, one hypothesis


def label_before(crops: Crops, t: int) -> Tuple[Optional[int], Optional[str]]:
    return next(((f, i) for f, i in reversed(crops) if f < t and i is not None), (None, None))


def label_after(crops: Crops, t: int) -> Tuple[Optional[int], Optional[str]]:
    return next(((f, i) for f, i in crops if f >= t and i is not None), (None, None))


def check_event(p: dict, crops_of: Callable[[int], Crops]) -> dict:
    t = p["frame"]
    if p["type"] == "swap":
        (fb, b), (fa, a) = label_before(crops_of(p["hypo_ids"][0]), t), label_after(crops_of(p["hypo_ids"][0]), t)
        status = "unlabelled" if b is None or a is None else "label_change" if a != b else "no_change"
        return {"label_before": b, "frame_before": fb, "label_after": a, "frame_after": fa, "status": status}
    h1, h2 = p["hypo_ids"][0], p["hypo_ids"][-1]
    (fb, b), (fa, a) = label_before(crops_of(h1), t), label_after(crops_of(h2), t)
    status = "unlabelled" if b is None or a is None else "same_gt" if a == b else "different_gt"
    return {"label_h1_before": b, "frame_h1_before": fb, "label_h2_after": a, "frame_h2_after": fa, "status": status}


def counts(problems: Iterable[dict]) -> dict:
    """{"swap": {n, label_change, no_change, unlabelled, no_check, no_change_ids}, "switch": {n, same_gt, different_gt, unlabelled, no_check}}
    over the swap / switch problems with a frame (no_check = problems without an event_check: a track set from before it existed)."""
    out = {"swap": {"n": 0, "label_change": 0, "no_change": 0, "unlabelled": 0, "no_check": 0, "no_change_ids": []},
           "switch": {"n": 0, "same_gt": 0, "different_gt": 0, "unlabelled": 0, "no_check": 0}}
    for p in problems:
        if p["type"] not in out or p.get("frame") is None:
            continue
        c = out[p["type"]]
        c["n"] += 1
        st = (p.get("event_check") or {}).get("status")
        c[st or "no_check"] += 1
        if st == "no_change":
            c["no_change_ids"].append(p["problem_id"])
    return out


def merge(a: dict, b: dict) -> dict:
    return {t: {k: (a[t][k] + b[t][k]) for k in a[t]} for t in a}


def counts_lines(c: dict) -> str:
    s, w = c["swap"], c["switch"]
    return (f"swap events: {s['n']}, label change confirmed: {s['label_change']}, no change: {s['no_change']}, unlabelled: {s['unlabelled']}"
            f"; switch events: {w['n']}, same GT: {w['same_gt']}, different GT: {w['different_gt']}, unlabelled: {w['unlabelled']}")


def no_change_line(problems: Iterable[dict], shown: int = 10) -> str:
    """One line for the reports: the swaps whose labels do not change at T (they are not real swaps by the labels)."""
    c = counts(problems)["swap"]
    ids = c["no_change_ids"]
    more = f", ... {len(ids) - shown} more" if len(ids) > shown else ""
    note = f"; {c['no_check']} swap problems have no event_check (old track set: run --refresh-events)" if c["no_check"] else ""
    return f"events whose labels do not change at T: {c['no_change']} (" + (", ".join(ids[:shown]) + more if ids else "none") + ")" + note


def t_text(p: dict) -> str:
    """`T=282` for sheet titles; a swap adds its last old frame: `T=282 (last old frame 265)`."""
    a = p.get("last_old_frame")
    return f"T={p['frame']}" + ("" if a is None else f" (last old frame {a})")
