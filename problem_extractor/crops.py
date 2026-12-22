"""Problem crop dataset (spec: docs/PROBLEM_PIPELINE.md section 3; v2 rules: docs/PROBLEM_REID_V2.md sections 3-5).

Crops are taken for swap and switch problems only. For each problem and each involved hypothesis id, the frames within
+-window of the event frame that have a predicted box are cut ("history" tracks, role event/window). With candidates on,
every other track with a box at the event frame gets one crop (kind "candidate", role "candidate"). Every problem keeps
its own copy of a crop: a crop used by two problems is written twice, under crops/<problem_id>/<hypo_id>/<frame>.jpg,
and each copy is its own track. History tracks with fewer than min_track_crops accepted crops are dropped and listed in
identity_notes.

Crop label (contract 5b): the annotation track id whose box at the same frame has IoU >= 0.5 with the tracking box
(best IoU wins), else null with label_source "unlabelled". Track label: the most frequent crop label. The association
labels of the hypo are kept as assoc_gt_ids for reference only.
Letterboxing reuses dataset_generator.geometry.letterbox_crop.
"""
from __future__ import annotations

import bisect
import json
import logging
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2

from dataset_generator.geometry import is_cut_by_edge, letterbox_crop

from .annotations import AnnBoxes, annotation_id
from .parsers import N_KEYPOINTS, Pred
from .problems import TrackBoxes

log = logging.getLogger("problem_extractor")
CROP_TYPES = ("swap", "switch")
JPEG_QUALITY = 95


def crop_label(anns: Optional[AnnBoxes], frame: int, p: Pred) -> Tuple[Optional[str], str]:
    """Crop label (contract 5b): annotation track id with IoU >= 0.5 to the tracking box at frame, else unlabelled."""
    aid = annotation_id(anns or {}, frame, (p.x, p.y, p.w, p.h))
    return (aid, "annotation_iou") if aid is not None else (None, "unlabelled")


def track_identity(ids: List[Optional[str]]) -> Optional[str]:
    """Track label: the most frequent non-null annotation id of its crops (ties: smaller id). None if no crop is labelled."""
    counts = Counter(i for i in ids if i is not None)
    return max(counts, key=lambda i: (counts[i], -int(i))) if counts else None


def gap_before(frames: List[int], f: int) -> int:
    """Missing frames between the previous box of the track and f (0 if contiguous or no previous box). frames sorted."""
    i = bisect.bisect_left(frames, f)
    return f - frames[i - 1] - 1 if i > 0 else 0


def lost_frames(frames: List[int], lo: int, hi: int) -> List[int]:
    """Frames in [lo, hi] with no box although the track has boxes before and after them. frames sorted, non-empty."""
    have = set(frames)
    return [g for g in range(max(lo, frames[0]), min(hi, frames[-1]) + 1) if g not in have] if frames else []


def kalman_box(track: Dict[int, Pred], frames: List[int], t: int) -> Optional[List[float]]:
    """Predicted top-left box at t (contract 3): the last box before t (f_last) and up to 5 contiguous boxes ending there.
    v = finite difference of the box centres over that run (px per frame); box = b_last + v * (t - f_last), same w, h.
    None if there is no box before t or fewer than 2 contiguous boxes end at f_last. frames sorted."""
    i = bisect.bisect_left(frames, t) - 1          # largest box frame strictly before t
    if i < 1:
        return None
    j = i
    while j > 0 and i - j < 4 and frames[j] - frames[j - 1] == 1:
        j -= 1
    if j == i:
        return None
    b0, b1 = track[frames[j]], track[frames[i]]
    span = frames[i] - frames[j]
    vx = ((b1.x + b1.w / 2) - (b0.x + b0.w / 2)) / span
    vy = ((b1.y + b1.h / 2) - (b0.y + b0.h / 2)) / span
    dt = t - frames[i]
    return [b1.x + vx * dt, b1.y + vy * dt, b1.w, b1.h]


def keypoint_meta(p: Pred) -> Optional[dict]:
    """Keypoint visibility of one crop (visible = visibility != 0); None when the line had no keypoint columns."""
    if p.visible is None:
        return None
    idx = [k for k, v in enumerate(p.visible) if v]
    return {"n_total": N_KEYPOINTS, "n_visible": len(idx), "visible": list(p.visible), "visible_indices": idx}


def history_lo(p: dict, window: int) -> int:
    """First frame of the history window of a swap / switch problem: T - window, or the last old frame of a swap when it is earlier."""
    a = p.get("last_old_frame")
    return p["frame"] - window if a is None else min(p["frame"] - window, a)


def plan_requests(problems: List[dict], tracking: TrackBoxes, window: int,
                  candidates: bool) -> Dict[Tuple[str, int, int], dict]:
    """(problem_id, track id, frame) -> {kind, role, event}. History: frames [T-window, T+window] with a box, for each
    involved hypo (a swap's history also reaches back to its last old frame). Candidates: every other track with a box at T (one frame)."""
    reqs: Dict[Tuple[str, int, int], dict] = {}
    for p in problems:
        if p["type"] not in CROP_TYPES or p["frame"] is None:   # a switch whose h2 has no box has no event frame
            continue
        pid, ev = p["problem_id"], p["frame"]
        involved = sorted(set(p["hypo_ids"]))
        for h in involved:
            for f in range(max(0, history_lo(p, window)), ev + window + 1):
                if f in tracking.get(h, {}):
                    reqs[(pid, h, f)] = {"kind": "history", "role": "event" if f == ev else "window", "event": ev}
        if candidates:
            for c in tracking:
                if c not in involved and ev in tracking[c]:
                    reqs[(pid, c, ev)] = {"kind": "candidate", "role": "candidate", "event": ev}
    return reqs


def reset_video_dir(video_out: Path) -> None:
    if video_out.exists():
        shutil.rmtree(video_out)


def export_video_crops(video_id: str, video_file: Path, video_out: Path, problems: List[dict], tracking: TrackBoxes,
                       window: int, crop_size: int, min_box_px: int, source: dict, candidates: bool = False,
                       min_track_crops: int = 1, assoc: Optional[Dict[int, Set[int]]] = None,
                       mode: str = "predictions", annotations: Optional[AnnBoxes] = None) -> dict:
    """Write crops and meta.json for one video. Returns the meta dict (also written to video_out/meta.json)."""
    assoc = assoc or {}
    problems = [p for p in problems if p["type"] in CROP_TYPES and p["frame"] is not None]
    # 1. Requests: one per (problem, track id, frame).
    reqs = plan_requests(problems, tracking, window, candidates)
    event_of = {p["problem_id"]: p["frame"] for p in problems if p["type"] in CROP_TYPES}
    kind_of = {(pid, h): r["kind"] for (pid, h, _), r in reqs.items()}
    identity_notes: List[dict] = []
    for p in problems:  # a history hypo with no box in the window is reported, not skipped silently
        if p["type"] not in CROP_TYPES:
            continue
        for h in sorted(set(p["hypo_ids"])):
            if kind_of.get((p["problem_id"], h)) != "history":
                identity_notes.append({"track_id": f"{p['problem_id']}_{h}", "problem_id": p["problem_id"],
                                       "hypo_id": h, "identity_id": None, "reason": "no box in window",
                                       "dropped": True})
                log.warning("%s: %s_%d has no box in the window", video_id, p["problem_id"], h)

    by_box: Dict[Tuple[int, int], List[Tuple[str, dict]]] = {}
    for (pid, h, f), r in reqs.items():
        by_box.setdefault((h, f), []).append((pid, r))

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise RuntimeError(f"{video_id}: cannot open video {video_file}")
    img_w, img_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

    # 2. Accept or reject each box once (rejection is a property of the box; problem_ids lists who asked for it).
    rejected: List[dict] = []
    accepted: Dict[Tuple[int, int], dict] = {}
    for (h, f), asks in sorted(by_box.items()):
        b = tracking[h][f]
        box = {"x": b.x, "y": b.y, "w": b.w, "h": b.h}
        base = {"track_id": str(h), "frame": f, "bbox": [b.x, b.y, b.w, b.h], "problem_ids": sorted({pid for pid, _ in asks})}
        if min(b.w, b.h) < min_box_px:
            rejected.append({**base, "reason": "too_small"})
            log.info("%s: skip hypo %d frame %d, box %.1fx%.1f < %d px", video_id, h, f, b.w, b.h, min_box_px)
        elif is_cut_by_edge(box, img_w, img_h):
            rejected.append({**base, "reason": "cut_by_edge"})
        else:
            accepted[(h, f)] = {"box": box, "bbox": base["bbox"]}

    # 3. Decode the video once, sequentially; write one copy of each accepted crop per requesting problem.
    sel = {k: v for k, v in by_box.items() if k in accepted}
    by_frame: Dict[int, List[int]] = {}
    for (h, f) in sel:
        by_frame.setdefault(f, []).append(h)
    sorted_frames = {h: sorted(tracking[h]) for h in {h for (h, _) in sel}}
    decoded: Set[Tuple[int, int]] = set()
    kept: List[dict] = []
    if sel:
        max_f = max(by_frame)
        idx = 0
        while idx <= max_f:
            ok, img = cap.read()
            if not ok:
                break
            for h in sorted(by_frame.get(idx, [])):
                crop, _, pad_x, pad_y = letterbox_crop(img, accepted[(h, idx)]["box"], crop_size)
                p = tracking[h][idx]
                gap = gap_before(sorted_frames[h], idx)
                for pid, r in sorted(sel[(h, idx)], key=lambda t: t[0]):
                    rel = f"crops/{pid}/{h}/{idx}.jpg"
                    (video_out / "crops" / pid / str(h)).mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(video_out / rel), crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                        raise RuntimeError(f"cannot write {video_out / rel}")
                    identity, src = crop_label(annotations, idx, p)
                    kept.append({
                        "problem_id": pid, "hypo_id": h, "frame": idx, "crop_file": rel,
                        "identity_id": identity, "label_source": src,
                        "frame_offset_to_event": idx - r["event"],
                        "bbox": accepted[(h, idx)]["bbox"],
                        "crop_transform": {"pad_x": pad_x, "pad_y": pad_y},
                        "role": r["role"],
                        "lost": gap > 0, "gap_frames": gap,
                        "velocity": None if p.vel is None else list(p.vel),  # raw tracker cols 103-106, not used for prediction
                        "keypoints": keypoint_meta(p),
                        **({"timestamp_s": round(idx / fps, 6)} if fps > 0 else {}),
                    })
                decoded.add((h, idx))
            idx += 1
    cap.release()
    for (h, f) in sorted(set(sel) - decoded):
        rejected.append({"track_id": str(h), "frame": f, "bbox": accepted[(h, f)]["bbox"],
                         "problem_ids": sorted({pid for pid, _ in sel[(h, f)]}), "reason": "frame_not_in_video"})
        log.warning("%s: frame %d not in video (hypo %d)", video_id, f, h)

    # 4. Track-level rules on the kept crops: short history tracks dropped (min_track_crops, v2 only: > 1), and
    #    candidates dropped for a problem with no history track left. Their files are removed.
    kept_hist = Counter((c["problem_id"], c["hypo_id"]) for c in kept if kind_of[(c["problem_id"], c["hypo_id"])] == "history")
    dropped: Set[Tuple[str, int]] = set()
    for (pid, h), kind in sorted(kind_of.items()):
        if kind == "history" and min_track_crops > 1 and kept_hist[(pid, h)] < min_track_crops:
            dropped.add((pid, h))
            reason = f"{pid}: history track has {kept_hist[(pid, h)]} crop(s), below min_track_crops {min_track_crops}"
            identity_notes.append({"track_id": f"{pid}_{h}", "problem_id": pid, "hypo_id": h, "identity_id": None,
                                   "reason": reason, "dropped": True})
            log.warning("%s: track %s_%d dropped (%s)", video_id, pid, h, reason)
    for p in problems:
        pid = p["problem_id"]
        if p["type"] not in CROP_TYPES or not candidates:
            continue
        cands = [(pid, c) for (q, c), k in kind_of.items() if q == pid and k == "candidate"]
        live = any(kind_of.get((pid, h)) == "history" and (pid, h) not in dropped for h in p["hypo_ids"])
        if not cands or live:
            continue
        dropped.update(cands)
        identity_notes.append({"track_id": None, "problem_id": pid, "hypo_id": None, "identity_id": None,
                               "reason": f"{pid}: no history track kept, candidates not written", "dropped": True})
        log.warning("%s: %s has no history track kept; its candidates are not written", video_id, pid)
    for (pid, h) in dropped:
        shutil.rmtree(video_out / "crops" / pid / str(h), ignore_errors=True)
    kept = [c for c in kept if (c["problem_id"], c["hypo_id"]) not in dropped]

    # 5. One track per (problem, track id) copy, and meta.json.
    per_copy: Dict[Tuple[str, int], List[dict]] = {}
    for c in kept:
        per_copy.setdefault((c["problem_id"], c["hypo_id"]), []).append(c)
    tracks = []
    label_counts: Counter = Counter()
    for (pid, h) in sorted(per_copy):
        crops = sorted(per_copy[(pid, h)], key=lambda c: c["frame"])
        ev = event_of[pid]
        tid = f"{pid}_{h}" if kind_of[(pid, h)] == "history" else f"{pid}_c{h}"
        identity = track_identity([c["identity_id"] for c in crops])
        kalman = kalman_box(tracking[h], sorted(tracking[h]), ev) if kind_of[(pid, h)] == "history" else None
        for c in crops:
            label_counts[c["label_source"]] += 1
            c.pop("problem_id")
            c.pop("hypo_id")
        tracks.append({"track_id": tid, "tracklet_id": tid, "problem_id": pid, "hypo_id": h,
                       "kind": kind_of[(pid, h)], "identity_id": identity,
                       "label_source": "annotation_iou" if identity is not None else "unlabelled",
                       "assoc_gt_ids": sorted(assoc.get(h, set())),
                       "lost_frames": lost_frames(sorted(tracking[h]), ev - window, ev + window),
                       "kalman_pred_box": kalman, "kalman_source": "box_history" if kalman else None,
                       "crops": crops})

    meta = {
        "video_id": video_id,
        "n_crops": len(kept),
        "n_tracks": len(tracks),
        "tracks": tracks,
        "label_source_counts": dict(sorted(label_counts.items())),
        "rejected_crops": rejected,
        "identity_notes": identity_notes,
        "crop_params": {"size": crop_size, "window_frames": window, "min_box_px": min_box_px,
                        "min_track_crops": min_track_crops, "effective_fps": fps or None,
                        "image_size": [img_w, img_h]},
        "source": {**source, "mode": mode},
    }
    video_out.mkdir(parents=True, exist_ok=True)
    with open(video_out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta
