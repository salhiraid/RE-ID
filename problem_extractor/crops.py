"""Problem crop dataset (spec: docs/PROBLEM_PIPELINE.md section 3).

Crops are taken for swap and switch problems only. For each problem and each involved hypothesis id, the frames within
+-window of the event frame that have a predicted box are cut. Every problem keeps its own copy of a crop: a crop used by
two problems is written twice, under crops/<problem_id>/<hypo_id>/<frame>.jpg, and each copy is its own track.

Identity label (per problem, applied to every crop of that problem):
  switch: the switch's GT id if exactly one (label_source "switch_gt"); several -> null, "ambiguous"; none -> null, "unknown".
  swap:   the GT id of the swap's hypothesis if exactly one (label_source "swap_gt"); several or none -> null, "unknown".
Letterboxing reuses dataset_generator.geometry.letterbox_crop.
"""
from __future__ import annotations

import json
import logging
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2

from dataset_generator.geometry import is_cut_by_edge, letterbox_crop

from .problems import TrackBoxes

log = logging.getLogger("problem_extractor")
CROP_TYPES = ("swap", "switch")
JPEG_QUALITY = 95


def label_for(problem: dict) -> Tuple[Optional[str], str, Optional[str]]:
    """(identity_id, label_source, note) for every crop of a swap or switch problem. note is None when labelled."""
    pid, gts = problem["problem_id"], problem["gt_ids"]
    if problem["type"] == "switch":
        if len(gts) == 1:
            return str(gts[0]), "switch_gt", None
        if len(gts) > 1:
            return None, "ambiguous", f"{pid}: several common GT ids {gts} (switch label not chosen)"
        return None, "unknown", f"{pid}: no GT id for the switch"
    if len(gts) == 1:
        return str(gts[0]), "swap_gt", None
    if not gts:
        return None, "unknown", f"{pid}: swap hypo has no GT association"
    return None, "unknown", f"{pid}: swap hypo has several GT ids {gts}"


def export_video_crops(video_id: str, video_file: Path, video_out: Path, problems: List[dict], tracking: TrackBoxes,
                       window: int, crop_size: int, min_box_px: int, source: dict) -> dict:
    """Write crops and meta.json for one video. Returns the meta dict (also written to video_out/meta.json)."""
    # 1. Requests: one per (problem, hypo, frame). pids_of maps (hypo, frame) to the problems that want that box.
    event_of: Dict[str, int] = {}
    wanted: Dict[Tuple[str, int], List[int]] = {}
    pids_of: Dict[Tuple[int, int], Set[str]] = {}
    for p in problems:
        if p["type"] not in CROP_TYPES:
            continue
        ev = p["frame"]
        event_of[p["problem_id"]] = ev
        for h in sorted(set(p["hypo_ids"])):
            frames = [f for f in range(max(0, ev - window), ev + window + 1) if f in tracking.get(h, {})]
            if frames:
                wanted[(p["problem_id"], h)] = frames
            for f in frames:
                pids_of.setdefault((h, f), set()).add(p["problem_id"])

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise RuntimeError(f"{video_id}: cannot open video {video_file}")
    img_w, img_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

    # 2. Accept or reject each box once (rejection is a property of the box; problem_ids lists who asked for it).
    rejected: List[dict] = []
    accepted: Dict[Tuple[int, int], dict] = {}
    for (h, f), pids in sorted(pids_of.items()):
        b = tracking[h][f]
        box = {"x": b.x, "y": b.y, "w": b.w, "h": b.h}
        base = {"track_id": str(h), "frame": f, "bbox": [b.x, b.y, b.w, b.h], "problem_ids": sorted(pids)}
        if min(b.w, b.h) < min_box_px:
            rejected.append({**base, "reason": "too_small"})
            log.info("%s: skip hypo %d frame %d, box %.1fx%.1f < %d px", video_id, h, f, b.w, b.h, min_box_px)
        elif is_cut_by_edge(box, img_w, img_h):
            rejected.append({**base, "reason": "cut_by_edge"})
        else:
            accepted[(h, f)] = {"box": box, "bbox": base["bbox"], "pids": pids}

    # 3. Decode the video once, sequentially; write one copy of each accepted crop per requesting problem.
    labels = {p["problem_id"]: label_for(p) for p in problems if p["type"] in CROP_TYPES}
    by_frame: Dict[int, List[int]] = {}
    for (h, f) in accepted:
        by_frame.setdefault(f, []).append(h)
    decoded: Set[int] = set()
    kept: List[dict] = []
    if accepted:
        max_f = max(by_frame)
        idx = 0
        while idx <= max_f:
            ok, img = cap.read()
            if not ok:
                break
            for h in sorted(by_frame.get(idx, [])):
                rec = accepted[(h, idx)]
                crop, _, pad_x, pad_y = letterbox_crop(img, rec["box"], crop_size)
                for pid in sorted(rec["pids"]):
                    rel = f"crops/{pid}/{h}/{idx}.jpg"
                    (video_out / "crops" / pid / str(h)).mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(video_out / rel), crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                        raise RuntimeError(f"cannot write {video_out / rel}")
                    ev = event_of[pid]
                    identity, src, _ = labels[pid]
                    kept.append({
                        "problem_id": pid, "hypo_id": h, "frame": idx, "crop_file": rel,
                        "identity_id": identity, "label_source": src,
                        "frame_offset_to_event": idx - ev,
                        "bbox": rec["bbox"],
                        "crop_transform": {"pad_x": pad_x, "pad_y": pad_y},
                        "role": "event" if idx == ev else "window",
                        **({"timestamp_s": round(idx / fps, 6)} if fps > 0 else {}),
                    })
                decoded.add(idx)
            idx += 1
    cap.release()
    for (h, f), rec in accepted.items():
        if f not in decoded:
            rejected.append({"track_id": str(h), "frame": f, "bbox": rec["bbox"],
                             "problem_ids": sorted(rec["pids"]), "reason": "frame_not_in_video"})
            log.warning("%s: frame %d not in video (hypo %d)", video_id, f, h)

    # 4. One track per (problem, hypo) copy, and meta.json.
    per_copy: Dict[Tuple[str, int], List[dict]] = {}
    for c in kept:
        per_copy.setdefault((c["problem_id"], c["hypo_id"]), []).append(c)
    tracks, identity_notes = [], []
    label_counts: Counter = Counter()
    for (pid, h) in sorted(per_copy):
        crops = sorted(per_copy[(pid, h)], key=lambda c: c["frame"])
        identity, src, note = labels[pid]
        tid = f"{pid}_{h}"
        if note is not None:
            identity_notes.append({"track_id": tid, "problem_id": pid, "hypo_id": h, "identity_id": None,
                                   "reason": note})
            log.warning("%s: track %s identity_id set to null (%s)", video_id, tid, note)
        for c in crops:
            label_counts[c["label_source"]] += 1
            c.pop("problem_id")
            c.pop("hypo_id")
        tracks.append({"track_id": tid, "tracklet_id": tid, "problem_id": pid, "hypo_id": h,
                       "identity_id": identity, "label_source": src, "crops": crops})

    meta = {
        "video_id": video_id,
        "n_crops": len(kept),
        "n_tracks": len(tracks),
        "tracks": tracks,
        "label_source_counts": dict(sorted(label_counts.items())),
        "rejected_crops": rejected,
        "identity_notes": identity_notes,
        "crop_params": {"size": crop_size, "window_frames": window, "min_box_px": min_box_px,
                        "effective_fps": fps or None, "image_size": [img_w, img_h]},
        "source": {**source, "mode": "predictions"},
    }
    video_out.mkdir(parents=True, exist_ok=True)
    with open(video_out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def reset_video_dir(video_out: Path) -> None:
    if video_out.exists():
        shutil.rmtree(video_out)
