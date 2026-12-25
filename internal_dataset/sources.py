"""Read vehicle crops into one flat list, whatever they come from.

    crops = load_kit("/data/car_dataset")                       # dataset_generator output or problem_extractor track_set
    crops = load_folder("/data/crops", r"(?P<video>[^/]+)/(?P<track>[^/]+)/(?P<frame>\\d+)\\.jpg")   # images only, no annotation

Crop.vehicle is the ground-truth vehicle inside one video ("<video>:<annotation id>") or None. A tracker id is never used as ground truth:
in a track_set (made from tracker hypotheses) the vehicle is the per-crop annotation label, and Crop.track is the hypothesis; in a
dataset_generator set (made from annotations) both are the annotation track.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
OVERLAP_OCCLUDED = 0.3  # same threshold as reid_eval_kit


@dataclass
class Crop:
    uid: str                       # "<video>/<relative file>", unique
    path: Path
    video: str = "unknown"
    site: str | None = None
    track: str | None = None       # who produced the crop: annotation track or tracker hypothesis; None = no track information
    vehicle: str | None = None     # ground-truth vehicle, None = unlabelled
    frame: int | None = None
    time_s: float | None = None
    size: tuple | None = None      # (w, h) of the box in the video frame, pixels
    box: tuple | None = None       # (x, y, w, h) in the video frame
    pad: tuple = (0, 0)            # letterbox padding of the stored image
    pos: tuple | None = None       # road position, metres
    dist: float | None = None      # metres to the camera centre
    occluded: bool | None = None
    visible: np.ndarray | None = None  # keypoint visibility
    # filled by views.py
    azimuth: float | None = None   # signed degrees, 0 = we see the front, +-180 = the rear, > 0 = the left side
    view: str = "unknown"
    # filled by build.py
    feat: np.ndarray | None = None  # unit-length encoder feature


def _kit_video(folder: Path) -> list[Crop]:
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    vid, from_tracker = meta["video_id"], "track_set_version" in meta
    site = meta.get("site")
    site = None if site == vid else site  # track_set writes site = video id when the site is not known
    out = []
    for tr in meta["tracks"]:
        track = str(tr.get("hypo_id", tr["track_id"]))
        for c in tr["crops"]:
            rel = c["crop_file"].replace("\\", "/")
            label = c.get("identity_id") if from_tracker else tr.get("identity_id") or tr["track_id"]
            ct, wh = c.get("crop_transform") or {}, c.get("bbox_wh") or (c.get("bbox") or [])[2:4]
            occ, over = c.get("occluded_annot"), c.get("overlap_by_closer_box")
            ok = c.get("position_reliable") and c.get("position_road_m") is not None
            kp = (c.get("keypoints") or {}).get("visible")
            out.append(Crop(
                uid=f"{vid}/{rel}", path=folder / rel, video=vid, site=site, track=track,
                vehicle=None if label is None else f"{vid}:{label}", frame=int(c["frame"]), time_s=c.get("timestamp_s"),
                size=(float(wh[0]), float(wh[1])) if len(wh) == 2 else None,
                box=tuple(c["bbox"]) if len(c.get("bbox") or []) == 4 else None, pad=(int(ct.get("pad_x") or 0), int(ct.get("pad_y") or 0)),
                pos=tuple(c["position_road_m"][:2]) if ok else None, dist=c.get("distance_m") if ok else None,
                occluded=None if occ is None and over is None else bool(occ) or (over or 0) > OVERLAP_OCCLUDED,
                visible=None if kp is None else np.asarray(kp, dtype=bool)))
    return out


def load_kit(root) -> list[Crop]:
    metas = sorted(Path(root).glob("videos/*/meta.json"))
    if not metas:
        raise SystemExit(f"{root}: no videos/*/meta.json (expected the output of dataset_generator or a track_set)")
    return [c for m in metas for c in _kit_video(m.parent)]


def load_folder(root, pattern: str | None = None, fps: float | None = None) -> list[Crop]:
    """Every image under root. pattern: regex on the relative posix path with any of the named groups video, track, frame, photo (the picture a
    crop was cut from) and vehicle (the vehicle is known, e.g. one folder per vehicle: with labels: photos nobody is asked about it).
    Without a pattern nothing is guessed from the names: every image is its own node and no two images are known to be different."""
    root, rx, out, missed = Path(root), re.compile(pattern) if pattern else None, [], 0
    for p in sorted(q for q in root.rglob("*") if q.suffix.lower() in IMAGE_EXT):
        rel = p.relative_to(root).as_posix()
        g = {}
        if rx:
            m = rx.search(rel)
            missed += m is None
            g = m.groupdict() if m else {}
        frame = int(g["frame"]) if g.get("frame") else None
        if g.get("photo"):  # vehicles cut out of one photo are different vehicles, like those of one video frame
            g["video"], frame = f"photo {g['photo']}", 0
        out.append(Crop(uid=rel, path=p, video=g.get("video") or "unknown", track=g.get("track"), frame=frame, vehicle=g.get("vehicle"),
                        time_s=frame / fps if frame is not None and fps else None))
    if not out:
        raise SystemExit(f"{root}: no image found")
    if missed:
        raise SystemExit(f"{missed} of {len(out)} image paths do not match the pattern {pattern!r}; first path: {out[0].uid}")
    return out


def unpad(img: np.ndarray, pad=(0, 0)) -> np.ndarray:
    """Cut the letterbox padding: the recorded one, else symmetric black bars (raw folders of letterboxed crops)."""
    h, w = img.shape[:2]
    px, py = pad
    if not px and not py:
        grey = img.max(axis=2)
        rows, cols = np.flatnonzero(grey.max(axis=1) > 12), np.flatnonzero(grey.max(axis=0) > 12)
        if len(rows) and len(cols):
            top, left = min(rows[0], h - 1 - rows[-1]), min(cols[0], w - 1 - cols[-1])
            px, py = (left if left > 0.04 * w else 0), (top if top > 0.04 * h else 0)
    return img[py:h - py, px:w - px] if w - 2 * px >= 8 and h - 2 * py >= 8 else img


def read_crop(c: Crop) -> np.ndarray:
    """BGR vehicle image without letterbox padding."""
    img = cv2.imread(str(c.path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read {c.path}")
    if c.size is None:
        c.size = (float(img.shape[1]), float(img.shape[0]))
    return unpad(img, c.pad)
