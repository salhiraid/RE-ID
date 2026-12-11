"""Problem crop dataset (spec: docs/PROBLEM_PIPELINE.md section 3).

Crops are taken for swap and switch problems only: frames within +-window of the event frame, for every involved
hypothesis id, using the predicted box of the tracking file. Letterboxing reuses dataset_generator.geometry.letterbox_crop.
"""
from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2

from dataset_generator.geometry import is_cut_by_edge, letterbox_crop

from .problems import TrackBoxes

log = logging.getLogger("problem_extractor")
CROP_TYPES = ("swap", "switch")
JPEG_QUALITY = 95


def _identity_note(h: int, gts: Set[int]) -> Tuple[Optional[str], Optional[str]]:
    if len(gts) == 1:
        return str(next(iter(gts))), None
    if not gts:
        return None, "no GT association"
    return None, f"several GT ids {sorted(gts)}"


def export_video_crops(video_id: str, video_file: Path, video_out: Path, problems: List[dict], tracking: TrackBoxes,
                       identity_map: Dict[int, Set[int]], window: int, crop_size: int, min_box_px: int,
                       source: dict) -> dict:
    """Write crops and meta.json for one video. Returns the meta dict (also written to video_out/meta.json)."""
    # 1. Requests: (hypo, frame) -> problems and event frames that want this crop.
    req_problems: Dict[Tuple[int, int], Set[str]] = {}
    req_events: Dict[Tuple[int, int], Set[int]] = {}
    for p in problems:
        if p["type"] not in CROP_TYPES:
            continue
        ev = p["frame"]
        for h in p["hypo_ids"]:
            for f in range(max(0, ev - window), ev + window + 1):
                if f not in tracking.get(h, {}):
                    continue
                req_problems.setdefault((h, f), set()).add(p["problem_id"])
                req_events.setdefault((h, f), set()).add(ev)

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise RuntimeError(f"{video_id}: cannot open video {video_file}")
    img_w, img_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

    rejected: List[dict] = []
    accepted: Dict[Tuple[int, int], dict] = {}
    for (h, f), pids in sorted(req_problems.items()):
        x, y, w, hh = tracking[h][f]
        box = {"x": x, "y": y, "w": w, "h": hh}
        base = {"track_id": str(h), "frame": f, "bbox": [x, y, w, hh], "problem_ids": sorted(pids)}
        if min(w, hh) < min_box_px:
            rejected.append({**base, "reason": "too_small"})
            log.info("%s: skip hypo %d frame %d, box %.1fx%.1f < %d px", video_id, h, f, w, hh, min_box_px)
        elif is_cut_by_edge(box, img_w, img_h):
            rejected.append({**base, "reason": "cut_by_edge"})
        else:
            accepted[(h, f)] = {"box": box, **base}

    # 2. Decode the video once, sequentially, and cut the accepted frames.
    needed = {f for (_, f) in accepted}
    by_frame: Dict[int, List[Tuple[int, int]]] = {}
    for key in accepted:
        by_frame.setdefault(key[1], []).append(key)
    decoded: Set[int] = set()
    kept: List[dict] = []
    if needed:
        max_f = max(needed)
        idx = 0
        while idx <= max_f:
            ok, img = cap.read()
            if not ok:
                break
            for (h, f) in by_frame.get(idx, []):
                rec = accepted[(h, f)]
                crop, _, pad_x, pad_y = letterbox_crop(img, rec["box"], crop_size)
                rel = f"crops/{h}/{f}.jpg"
                (video_out / "crops" / str(h)).mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(video_out / rel), crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                    raise RuntimeError(f"cannot write {video_out / rel}")
                events = sorted(req_events[(h, f)])
                nearest = min(events, key=lambda e: (abs(f - e), e))
                kept.append({
                    "track_id": str(h), "frame": f, "crop_file": rel,
                    "problem_ids": rec["problem_ids"],
                    "frame_offset_to_event": f - nearest,
                    "bbox": rec["bbox"],
                    "crop_transform": {"pad_x": pad_x, "pad_y": pad_y},
                    "role": "event" if f in events else "window",
                    **({"timestamp_s": round(idx / fps, 6)} if fps > 0 else {}),
                })
                decoded.add(f)
            idx += 1
    cap.release()
    for (h, f), rec in accepted.items():
        if f not in decoded:
            rejected.append({"track_id": str(h), "frame": f, "bbox": rec["bbox"], "problem_ids": rec["problem_ids"],
                             "reason": "frame_not_in_video"})
            log.warning("%s: frame %d not in video (hypo %d)", video_id, f, h)

    # 3. Tracks and meta.json.
    identity_notes = []
    tracks = []
    per_track: Dict[int, List[dict]] = {}
    for c in kept:
        per_track.setdefault(int(c.pop("track_id")), []).append(c)
    for h in sorted(per_track):
        crops = sorted(per_track[h], key=lambda c: c["frame"])
        gts = identity_map.get(h, set())
        ident, note = _identity_note(h, gts)
        if note:
            identity_notes.append({"track_id": str(h), "identity_id": None, "reason": note, "gt_ids": sorted(gts)})
            log.warning("%s: track %d identity_id set to null (%s)", video_id, h, note)
        tracks.append({"track_id": str(h), "tracklet_id": f"{video_id}_{h}", "identity_id": ident, "crops": crops})

    meta = {
        "video_id": video_id,
        "n_crops": len(kept),
        "n_tracks": len(tracks),
        "tracks": tracks,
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
