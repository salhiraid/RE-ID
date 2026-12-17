"""Track dataset (stage 1): every tracked box of every frame of every video, as a reid_eval_kit dataset.

  python -m problem_extractor.track_dataset --config <yaml>

Output: <out_dir>/track_set/videos/<id>/meta.json and crops/<track_id>/<frame>.jpg, the layout that reid_eval_kit reads
(reid_eval_kit/DATASET_FORMAT.md). Each tracker hypothesis is one track (track_id = hypo id, tracklet_id = <id>_<hypo>).
A box is rejected (listed in rejected_crops, not a crop) when it is smaller than min_box_px or cut by the image edge,
or when its frame is not in the video. Labels: annotation id by IoU >= 0.5 at the same frame (problem_extractor.annotations);
the track identity is the most frequent crop label. Position: calibration/<id>.xml (MESTA) projects the ground point of
each box onto the road plane (see position_convention in meta.json and docs/DATASET_PIPELINE.md section 3).
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2

from dataset_generator.calib import CalibrationError, Parameters, Plane, load_calibration, zopen
from dataset_generator.geometry import ground_fraction, ground_point_px, is_cut_by_edge, letterbox_crop

from .annotations import annotation_id, load_annotations
from .crops import JPEG_QUALITY, keypoint_meta, track_identity
from .inputs import find_tracking_file, find_video, load_config, tracking_folder, tracking_index, video_index
from .parsers import Pred, parse_tracking, read_text
from .pipeline import check_out_dir

log = logging.getLogger("problem_extractor")
DEFAULT_FRACTIONS = {"verge": 0.25, "central": 0.5}  # used only with ground_convention: alternative
DEFAULT_PLANE_NORMAL = [0, 0, 1]


def load_occlusion(path: Path) -> Dict[Tuple[int, str], bool]:
    """(frame, annotation track id) -> the CVAT occluded attribute of that box. Empty if there is no file."""
    if not path.is_file():
        return {}
    out: Dict[Tuple[int, str], bool] = {}
    for tr in ET.parse(path).getroot().iter("track"):
        for bx in tr.iter("box"):
            if bx.get("outside") != "1":
                out[(int(bx.get("frame")), tr.get("id"))] = bx.get("occluded") == "1"
    return out


def expected_frame_size(cal_path: Path) -> Tuple[int, int, str]:
    """(width, height, mode): the size the tracking coordinates are in. Live window (sw/camera/live/resizing) when the
    calibration has those parameters, else the calibrated image (cam[context]/image_width x image_height)."""
    with zopen(str(cal_path)) as fh:
        P = Parameters(ET.fromstring(fh.read()))
    if P.has("sw/camera/live/resizing/width"):
        return P.readint("sw/camera/live/resizing/width"), P.readint("sw/camera/live/resizing/height"), "live window"
    return P.readint("cam[context]/image_width"), P.readint("cam[context]/image_height"), "calibrated image"


def position(cal, frac: float, plane: Plane, box: dict) -> Optional[Tuple[List[float], float]]:
    """Road position [x, y] (m) of the ground point of the box, and the distance (m) from the camera centre. None if the
    ground point does not project onto the plane."""
    X = cal.camera.projectinv(*ground_point_px(box, frac), plane)
    if X is None:
        return None
    return [float(X[0]), float(X[1])], cal.camera.distance_to_point(X)


def crop_record(frame: int, rel: str, p: Pred, box: dict, pad: Tuple[int, int], fps: float, label: Optional[str],
                src: str, occluded: Optional[bool], cal_on: bool, pos) -> dict:
    """One crop. Position fields are written only when the video has calibration (cal_on)."""
    rec = {"frame": frame, "crop_file": rel, "identity_id": label, "label_source": src,
           "bbox": [box["x"], box["y"], box["w"], box["h"]], "crop_transform": {"pad_x": pad[0], "pad_y": pad[1]},
           "keypoints": keypoint_meta(p)}
    if fps > 0:
        rec["timestamp_s"] = round(frame / fps, 6)
    if occluded is not None:
        rec["occluded_annot"] = occluded
    if cal_on:
        rec["position_reliable"] = pos is not None
        if pos is not None:
            rec["position_road_m"], rec["distance_m"] = [round(pos[0][0], 4), round(pos[0][1], 4)], round(pos[1], 3)
    return rec


def build_video(vid: str, video_file: Path, tracking: dict, anns: dict, occ: dict, cal_path: Optional[Path],
                cfg: dict, root: Path) -> dict:
    """Decode the video once, write one crop per kept box, return meta.json content."""
    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {video_file}")
    img_w, img_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if cal_path and cal_path.is_file():
        exp_w, exp_h, mode = expected_frame_size(cal_path)
        if (exp_w, exp_h) != (img_w, img_h):
            raise ValueError(f"video frame is {img_w}x{img_h} but the calibration expects {exp_w}x{exp_h} "
                             f"({mode}); the video does not match its calibration")
    cal = load_calibration(cal_path, video_size=(img_w, img_h)) if cal_path and cal_path.is_file() else None
    convention = cfg.get("ground_convention", "snippet")
    plane = Plane(point=[0, 0, 0], normal=cfg.get("plane_normal", DEFAULT_PLANE_NORMAL))
    fractions = cfg.get("alternative_fractions", DEFAULT_FRACTIONS)
    frac = ground_fraction(cal.road_side, convention, fractions) if cal is not None else None
    min_px, size = int(cfg["min_box_px"]), int(cfg["crop_size"])

    rejected: List[dict] = []
    accepted: Dict[Tuple[int, int], Pred] = {}
    for h, frames in tracking.items():
        for f, p in frames.items():
            box = {"x": p.x, "y": p.y, "w": p.w, "h": p.h}
            base = {"track_id": str(h), "frame": f, "bbox": [p.x, p.y, p.w, p.h]}
            if min(p.w, p.h) < min_px:
                rejected.append({**base, "reason": "too_small"})
            elif is_cut_by_edge(box, img_w, img_h):
                rejected.append({**base, "reason": "cut_by_edge"})
            else:
                accepted[(h, f)] = p

    by_frame: Dict[int, List[int]] = {}
    for (h, f) in accepted:
        by_frame.setdefault(f, []).append(h)
    kept: Dict[int, List[dict]] = {}
    decoded: set = set()
    if by_frame:
        idx = 0
        while idx <= max(by_frame):
            ok, img = cap.read()
            if not ok:
                break
            for h in sorted(by_frame.get(idx, [])):
                p = accepted[(h, idx)]
                box = {"x": p.x, "y": p.y, "w": p.w, "h": p.h}
                crop, _, pad_x, pad_y = letterbox_crop(img, box, size)
                rel = f"crops/{h}/{idx}.jpg"
                (root / "crops" / str(h)).mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(root / rel), crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                    raise RuntimeError(f"cannot write {root / rel}")
                aid = annotation_id(anns, idx, (p.x, p.y, p.w, p.h))
                occluded = occ.get((idx, aid)) if aid is not None else None
                pos = None
                if cal is not None:
                    pos = position(cal, frac, plane, box)
                kept.setdefault(h, []).append(crop_record(idx, rel, p, box, (pad_x, pad_y), fps, aid,
                                                          "annotation_iou" if aid else "unlabelled",
                                                          occluded, cal is not None, pos))
                decoded.add((h, idx))
            idx += 1
    cap.release()
    for (h, f) in sorted(set(accepted) - decoded):
        rejected.append({"track_id": str(h), "frame": f, "bbox": [accepted[(h, f)].x, accepted[(h, f)].y,
                                                                    accepted[(h, f)].w, accepted[(h, f)].h],
                         "reason": "frame_not_in_video"})

    n_boxes = sum(len(c) for c in kept.values()) + len(rejected)
    n_pos = sum("position_road_m" in c for cs in kept.values() for c in cs)
    if cal is not None and n_pos < 0.5 * n_boxes:
        log.warning("%s: only %d of %d crops have a road position (%.0f%%)", vid, n_pos, n_boxes, 100 * n_pos / n_boxes)
    tracks, labels = [], Counter()
    for h in sorted(kept):
        crops = sorted(kept[h], key=lambda c: c["frame"])
        for c in crops:
            labels[c["label_source"]] += 1
        ident = track_identity([c["identity_id"] for c in crops])
        tracks.append({"track_id": str(h), "tracklet_id": f"{vid}_{h}", "identity_id": ident,
                       "label_source": "annotation_iou" if ident is not None else "unlabelled", "crops": crops})
    return {
        "video_id": vid, "n_crops": sum(len(t["crops"]) for t in tracks), "n_tracks": len(tracks), "tracks": tracks,
        "label_source_counts": dict(labels), "rejected_crops": rejected,
        "calibration": {"available": cal is not None, "file": str(cal_path) if cal is not None else None,
                        "road_side": cal.road_side if cal is not None else None,
                        "subwindow": cal.subwindow if cal is not None else None},
        "positions_with_road_m": n_pos,
        "crop_params": {"size": size, "min_box_px": min_px, "effective_fps": fps, "image_size": [img_w, img_h],
                        "plane_normal": [float(v) for v in plane.normal] if cal is not None else None,
                        "position_convention": {"ground_convention": convention, "road_side": cal.road_side if cal is not None else None,
                                                "fraction_used": frac}},
    }


def run(cfg: dict) -> dict:
    """Write <out_dir>/track_set for every video with tracking. Returns the summary (also track_set/summary.json)."""
    if not cfg.get("videos_dir"):
        raise SystemExit("track_dataset needs videos_dir (the crops are cut from the videos)")
    out = Path(cfg["out_dir"]).resolve()
    check_out_dir(out)
    root = out / "track_set"
    if root.exists():
        if not cfg["overwrite"]:
            raise SystemExit(f"{root} exists and overwrite is false; set overwrite: true or a new out_dir")
        shutil.rmtree(root)
    index = tracking_index(tracking_folder(cfg))
    vindex = video_index(Path(cfg["videos_dir"]).resolve())
    ids = sorted(cfg["video_ids"] or index)
    cal_dir = Path(cfg["calibration_dir"]).resolve() if cfg.get("calibration_dir") else None
    ann_dir = Path(cfg["annotation_dir"]).resolve() if cfg.get("annotation_dir") else None
    summary: Dict[str, dict] = {"videos": {}, "missing_video": [], "errors": {}, "no_tracking": []}
    for vid in ids:
        tf = find_tracking_file(index, vid)
        if tf is None:
            summary["no_tracking"].append(vid)
            continue
        video = find_video(vindex, vid)
        if video is None:
            summary["missing_video"].append(vid)
            continue
        tracking, bad = parse_tracking(read_text(tf) or "", cfg["frame_base"])
        ann_path = ann_dir / f"{vid}.xml" if ann_dir else None
        anns = (load_annotations(ann_path) if ann_path else None) or {}
        occ = load_occlusion(ann_path) if ann_path else {}
        cal_path = cal_dir / f"{vid}.xml" if cal_dir else None
        try:
            meta = build_video(vid, video, tracking, anns, occ, cal_path, cfg, root / "videos" / vid)
        except (CalibrationError, RuntimeError, ValueError) as e:
            summary["errors"][vid] = str(e)
            log.error("%s: %s", vid, e)
            continue
        (root / "videos" / vid).mkdir(parents=True, exist_ok=True)
        (root / "videos" / vid / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        summary["videos"][vid] = {"n_crops": meta["n_crops"], "n_tracks": meta["n_tracks"],
                                  "calibration_available": meta["calibration"]["available"],
                                  "bad_tracking_lines": bad}
    summary["n_crops"] = sum(v["n_crops"] for v in summary["videos"].values())
    summary["n_tracks"] = sum(v["n_tracks"] for v in summary["videos"].values())
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="problem_extractor.track_dataset")
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    cfg = load_config(args.config)
    s = run(cfg)
    print(f"videos={len(s['videos'])} tracks={s['n_tracks']} crops={s['n_crops']} "
          f"errors={len(s['errors'])} out={Path(cfg['out_dir']).resolve() / 'track_set'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
