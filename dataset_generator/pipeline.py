"""Pipeline (spec sections 2-6): select videos, decide each box, compute viewpoint, write crops and meta.json.

Rejection reason codes (spec table + the extra codes this implementation adds, marked *):
  missing_file (1), calibration_mismatch* (1), video_error* (1),
  not_visible (2), frame_not_in_video* (2), too_small (2), duplicate_box* (2), ignore_zone (2),
  cut_by_edge (3), no_3d_position (3), wrong_class (5), outside_zone (5).
speed_too_low is not a removal: the crop is kept with view_bin = 'unknown'.
"""
from __future__ import annotations

import csv
import json
import logging
import random
import time
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import __version__
from .calib import Plane, load_calibration, CalibrationError
from .geometry import (ground_fraction, ground_point_px, is_cut_by_edge, passes_min_size, map_class,
                       in_zone, overlap_fraction, velocity_xy, view_azimuth_deg, viewpoint_bin,
                       letterbox_crop, sharpness)
from .inputs import discover, usable_ids, parse_cvat

VIEW_WINDOW_S = 0.5  # default of viewpoint.window_s, for configs written before it existed
log = logging.getLogger("dataset_generator")

REASON_STEP = {
    "missing_file": 1, "calibration_mismatch": 1, "video_error": 1,
    "not_visible": 2, "frame_not_in_video": 2, "too_small": 2, "duplicate_box": 2, "ignore_zone": 2,
    "cut_by_edge": 3, "no_3d_position": 3,
    "wrong_class": 5, "outside_zone": 5,
}
REMOVED_FIELDS = ["video_id", "track_id", "frame", "step", "reason", "label", "x", "y", "w", "h", "distance_m", "note"]


class VideoError(Exception):
    pass


def _git_root_of(path: Path):
    for p in [path, *path.parents]:
        if (p / ".git").exists():
            return p
    return None


def check_out_dir(out_dir: Path) -> None:
    repo = _git_root_of(out_dir.resolve())
    if repo is not None:
        raise SystemExit(f"refusing to write data inside a git repository ({repo}); set out_dir elsewhere")


def _ground_fracs(cfg) -> dict:
    g = cfg["geometry"]
    fr = g["alternative_fractions"]
    return {
        "verge": ground_fraction("verge", g["ground_convention"], fr),
        "central": ground_fraction("central", g["ground_convention"], fr),
    }


def _annotate(ann, cam, plane, cfg, road_side, n_frames):
    """One record per annotated box, with ground point, road position and distance (all boxes, not only kept)."""
    g = cfg["geometry"]
    frac = ground_fraction(road_side, g["ground_convention"], g["alternative_fractions"])
    recs = []
    for tid, t in ann.tracks.items():
        label = t["label"]
        cls = map_class(label, cfg["class_map"])
        for b in t["boxes"]:
            r = {"track_id": tid, "label": label, "class": cls, "frame": b.frame,
                 "x": b.x, "y": b.y, "w": b.w, "h": b.h, "occluded_annot": b.occluded,
                 "visible": not b.outside, "cut": is_cut_by_edge(
                     {"x": b.x, "y": b.y, "w": b.w, "h": b.h}, cam.image_width, cam.image_height),
                 "pos": None, "dist": None, "overlap": None}
            if r["visible"]:
                gx, gy = ground_point_px(r, frac)
                X = cam.projectinv(gx, gy, plane)
                if X is not None:
                    r["pos"] = (float(X[0]), float(X[1]))
                    r["dist"] = cam.distance_to_point(X)
            recs.append(r)
    # overlap_by_closer_box: max intersection-over-own-area with another visible box in the same frame that is closer
    by_frame = defaultdict(list)
    for r in recs:
        if r["visible"]:
            by_frame[r["frame"]].append(r)
    for rs in by_frame.values():
        for i in rs:
            if i["dist"] is None:
                continue
            best = 0.0
            for j in rs:
                if j is i or j["dist"] is None or j["track_id"] == i["track_id"]:
                    continue
                if j["dist"] < i["dist"]:
                    best = max(best, overlap_fraction(i, j))
            i["overlap"] = round(best, 4)
    return recs, frac


def _decide(r, ann, cfg, n_frames, seen):
    """Return (reason, step) for a rejected box, or None if the box passes all steps."""
    g = cfg["geometry"]
    if not r["visible"]:
        return "not_visible", 2
    if n_frames and r["frame"] >= n_frames:
        return "frame_not_in_video", 2
    key = (r["track_id"], r["frame"])
    if key in seen:
        return "duplicate_box", 2
    seen.add(key)
    if not passes_min_size(r, cfg["crop"]["min_box_px"]):
        return "too_small", 2
    cx, cy = r["x"] + r["w"] / 2, r["y"] + r["h"] / 2
    for z in ann.ignore_boxes.get(r["frame"], []):
        if g["ignore_test"] == "center" and in_zone(cx, cy, z):
            return "ignore_zone", 2
    if r["cut"] and g["cut_by_edge_action"] == "reject":
        return "cut_by_edge", 3
    if r["dist"] is None:
        return "no_3d_position", 3
    if r["class"] is None or r["class"] not in cfg["keep_classes"]:
        return "wrong_class", 5
    if r["dist"] >= g["distance_max_m"]:
        return "outside_zone", 5
    return None


def _viewpoint(pts, frame, own, fps, v, camera_xy):
    """pts: sorted list of (frame, x, y) of reliable road positions for the track; own: the one of `frame`, or None; v: config `viewpoint`.
    Returns (azimuth_deg or None, bin, speed or None). The driving direction is fitted over +-window_s (at least the neighbouring positions, for
    very low frame rates); the line of sight starts at the vehicle's position in this frame, or on the fitted line when that is not reliable."""
    frames = [p[0] for p in pts]
    half = v.get("window_s", VIEW_WINDOW_S) * fps
    near = pts[bisect_left(frames, frame - half):bisect_right(frames, frame + half)]
    if len({p[0] for p in near}) < 2:
        near = pts[max(0, bisect_left(frames, frame) - 1):bisect_right(frames, frame) + 1]
        if own is None and not (near and near[0][0] < frame < near[-1][0]):
            return None, "unknown", None
    t, xy = np.array([p[0] for p in near], dtype=float) / fps, np.array([p[1:] for p in near], dtype=float)
    motion = velocity_xy(t, xy)
    if motion is None:
        return None, "unknown", None
    speed = float(np.linalg.norm(motion))
    if speed <= v["speed_min_mps"]:
        return None, "unknown", speed
    here = np.array(own[1:]) if own is not None else xy.mean(0) + motion * (frame / fps - t.mean())
    az = view_azimuth_deg(motion, np.asarray(camera_xy) - here)
    if az is None:
        return None, "unknown", speed
    return round(az, 2), viewpoint_bin(az, v["front_max_deg"], v["rear_min_deg"]), speed


def process_video(vf, cfg, out_dir: Path, dry_run: bool, summary: dict, removed: list) -> dict:
    """Process one usable video. Returns the video summary counts; raises VideoError for hard errors."""
    vid = vf.video_id
    cap = cv2.VideoCapture(str(vf.video))
    if not cap.isOpened():
        raise VideoError(f"cannot open video {vf.video.name}")
    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    try:
        cal = load_calibration(vf.calibration, video_size=(vw, vh))
    except CalibrationError as e:
        cap.release()
        msg = str(e)
        raise VideoError(msg if msg.startswith("calibration_mismatch") else f"calibration: {msg}") from e
    cam = cal.camera
    if cfg["fps"]["source"] == "config":
        fps = float(cfg["fps"]["config_fps"])
    else:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not (fps > 0):
        cap.release()
        raise VideoError(f"invalid fps {fps}")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        ann = parse_cvat(vf.annotation, set(cfg["ignore_labels"]))
    except ValueError as e:
        cap.release()
        raise VideoError(f"annotation: {e}") from e
    plane = Plane(point=[0, 0, 0], normal=cfg["geometry"]["plane_normal"])
    recs, _ = _annotate(ann, cam, plane, cfg, cal.road_side, n_frames)
    summary["boxes"]["annotated"] += len(recs)
    summary["boxes"]["malformed_xml"] += ann.malformed

    # reliable road positions per track, for viewpoint
    pts_by_track = defaultdict(list)
    for r in recs:
        if r["pos"] is not None and not r["cut"]:
            pts_by_track[r["track_id"]].append((r["frame"], r["pos"][0], r["pos"][1]))
    for pts in pts_by_track.values():
        pts.sort()
    camera_xy = [float(v) for v in cam.extrinsics.translation[:2]]

    seen = set()
    kept, rejected = [], []
    for r in sorted(recs, key=lambda q: (q["track_id"], q["frame"])):
        reason = _decide(r, ann, cfg, n_frames, seen)
        if reason is None:
            kept.append(r)
        else:
            rejected.append((r, reason[0], reason[1]))
    for r, why, step in rejected:
        summary["steps"][str(step)][why] += 1
        removed.append(_removed_row(vid, r, step, why))

    # viewpoint for kept crops
    for r in kept:
        pts = pts_by_track.get(r["track_id"], [])
        own = (r["frame"], r["pos"][0], r["pos"][1]) if (r["pos"] is not None and not r["cut"]) else None
        az, vb, speed = _viewpoint(pts, r["frame"], own, fps, cfg["viewpoint"], camera_xy)
        r["az"], r["vbin"], r["speed"] = az, vb, speed
        summary["viewpoint"][vb] += 1

    # decode frames once: write kept crops, optionally rejected crops
    need_kept = defaultdict(list)
    for r in kept:
        need_kept[r["frame"]].append(r)
    need_rej = defaultdict(list)
    if cfg["crop"]["write_rejected_crops"] and not dry_run:
        for r, why, _ in rejected:
            if r["visible"] and r["frame"] < (n_frames or 10**12) and why not in ("duplicate_box",):
                need_rej[r["frame"]].append((r, why))
    decoded = set()
    crop_meta = {}
    if not dry_run:
        last = max([*need_kept.keys(), *need_rej.keys()], default=-1)
        vdir = out_dir / "videos" / vid
        idx = 0
        while idx <= last:
            ok, frame = cap.read()
            if not ok:
                break
            decoded.add(idx)
            for r in need_kept.get(idx, []):
                crop_meta[(r["track_id"], idx)] = _write_crop(frame, r, vdir, cfg, fps, kind="crops")
            for r, why in need_rej.get(idx, []):
                _write_crop(frame, r, vdir, cfg, fps, kind="rejected")
            idx += 1
    cap.release()

    # kept boxes whose frame could not be decoded are rejected (frame_not_in_video)
    final_kept = []
    for r in kept:
        if dry_run or r["frame"] in decoded:
            final_kept.append(r)
        else:
            summary["steps"]["2"]["frame_not_in_video"] += 1
            removed.append(_removed_row(vid, r, 2, "frame_not_in_video"))
            rejected.append((r, "frame_not_in_video", 2))

    tracks, rej_meta = _assemble(final_kept, rejected, crop_meta, cfg, fps, ann, vid)
    n_crops = sum(len(t["crops"]) for t in tracks)
    summary["kept"] += n_crops
    for t in tracks:
        summary["kept_by_class"][t["class"]] += len(t["crops"])

    meta = None
    if not dry_run:
        meta = _video_meta(vid, vf, cal, cfg, fps, tracks, rej_meta, n_crops)
        vdir = out_dir / "videos" / vid
        vdir.mkdir(parents=True, exist_ok=True)
        with open(vdir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
        summary["crops_written"] += n_crops
    return {"video_id": vid, "n_crops": n_crops, "n_tracks": len(tracks), "fps": fps,
            "calibration_road_side": cal.road_side}


def _removed_row(vid, r, step, why, note=""):
    return {"video_id": vid, "track_id": r["track_id"], "frame": r["frame"], "step": step, "reason": why,
            "label": r["label"], "x": round(r["x"], 2), "y": round(r["y"], 2), "w": round(r["w"], 2),
            "h": round(r["h"], 2), "distance_m": None if r["dist"] is None else round(r["dist"], 3), "note": note}


def _write_crop(frame, r, vdir: Path, cfg, fps, kind):
    box = {"x": r["x"], "y": r["y"], "w": r["w"], "h": r["h"]}
    size = cfg["crop"]["size"]
    crop, s, px, py = letterbox_crop(frame, box, size)
    d = vdir / kind / str(r["track_id"])
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{r['frame']}.jpg"
    cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, int(cfg["crop"]["jpeg_quality"])])
    meta = {"crop_file": f"{kind}/{r['track_id']}/{r['frame']}.jpg", "pad_x": px, "pad_y": py, "scale": s,
            "sharpness": round(sharpness(crop), 3)}
    return meta


def _assemble(kept, rejected, crop_meta, cfg, fps, ann, vid):
    tracks_map = {}
    for r in kept:
        cm = crop_meta.get((r["track_id"], r["frame"]), {})
        crop = {
            "crop_file": cm.get("crop_file", f"crops/{r['track_id']}/{r['frame']}.jpg"),
            "frame": r["frame"],
            "timestamp_s": round(r["frame"] / fps, 4),
            "bbox": [round(r["x"], 2), round(r["y"], 2), round(r["w"], 2), round(r["h"], 2)],
            "bbox_wh": [round(r["w"], 2), round(r["h"], 2)],
            "crop_transform": {"pad_x": cm.get("pad_x"), "pad_y": cm.get("pad_y"), "scale": cm.get("scale"),
                               "size": cfg["crop"]["size"]},
            "position_road_m": None if r["pos"] is None else [round(r["pos"][0], 4), round(r["pos"][1], 4)],
            "position_reliable": not r["cut"],
            "distance_m": None if r["dist"] is None else round(r["dist"], 3),
            "view_azimuth_deg": r.get("az"),
            "view_bin": r.get("vbin", "unknown"),
            "speed_mps": None if r.get("speed") is None else round(r["speed"], 3),
            "occluded_annot": r["occluded_annot"],
            "overlap_by_closer_box": r["overlap"],
            "quality": {"sharpness_laplacian_var": cm.get("sharpness"),
                        "box_min_side_px": round(min(r["w"], r["h"]), 2),
                        "box_area_px": round(r["w"] * r["h"], 1),
                        "edge_cut": r["cut"]},
        }
        t = tracks_map.setdefault(r["track_id"], {
            "track_id": r["track_id"], "tracklet_id": f"{vid}_{r['track_id']}", "label": r["class"],
            "cvat_label": r["label"], "class": r["class"], "crops": []})
        t["crops"].append(crop)
    tracks = []
    for tid in sorted(tracks_map):
        t = tracks_map[tid]
        t["crops"].sort(key=lambda c: c["frame"])
        tracks.append(t)
    rej_meta = []
    for r, why, step in rejected:
        rej_meta.append({"track_id": r["track_id"], "frame": r["frame"], "reason": why, "step": step,
                         "cvat_label": r["label"], "bbox": [round(r["x"], 2), round(r["y"], 2),
                                                             round(r["w"], 2), round(r["h"], 2)],
                         "distance_m": None if r["dist"] is None else round(r["dist"], 3)})
    return tracks, rej_meta


def _video_meta(vid, vf, cal, cfg, fps, tracks, rej_meta, n_crops):
    g, c, v = cfg["geometry"], cfg["crop"], cfg["viewpoint"]
    cam = cal.camera
    meta = {
        "video_id": vid,
        "n_crops": n_crops,
        "n_tracks": len(tracks),
        "calibration": {"available": True, "file": vf.calibration.name, "image_width": cam.image_width,
                        "image_height": cam.image_height, "focal_mm": cal.camera.camera.intrinsics.focal * 1000, "subwindow": cal.subwindow,
                        "road_side": cal.road_side,
                        "camera_dir": cal.camera_dir, "lane_count": cal.lane_count,
                        "lane_widths": cal.lane_widths},
        "crop_params": {"effective_fps": fps, "fps_source": cfg["fps"]["source"], "crop_size": c["size"],
                        "padding": "letterbox", "ground_convention": g["ground_convention"],
                        "ground_fractions": _ground_fracs(cfg), "generator_version": __version__},
        "quality_params": {"min_box_px": c["min_box_px"], "distance_max_m": g["distance_max_m"],
                           "cut_by_edge_action": g["cut_by_edge_action"], "speed_min_mps": v["speed_min_mps"],
                           "viewpoint_window_s": v.get("window_s", VIEW_WINDOW_S), "viewpoint_front_max_deg": v["front_max_deg"],
                           "viewpoint_rear_min_deg": v["rear_min_deg"], "overlap_occlusion_threshold": 0.3,
                           "keep_classes": cfg["keep_classes"]},
        "source_files": {"video": vf.video.name, "annotation": vf.annotation.name,
                         "calibration": vf.calibration.name},
        "tracks": tracks,
        "rejected_crops": rej_meta,
    }
    extra = cfg.get("video_metadata", {}).get(vid) or {}
    for k in ("site", "pov", "country", "orient", "time"):
        if k in extra:
            meta[k] = extra[k]
    return meta


def run(cfg: dict, config_path: Path) -> dict:
    out_dir = Path(cfg["out_dir"])
    dry_run = cfg["mode"] == "dry_run"
    root = Path(cfg["dataset_root"])
    if not root.is_dir():
        raise SystemExit(f"dataset_root does not exist or is not reachable: {root} (set it in the config or with --dataset-root)")
    check_out_dir(out_dir)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SystemExit(f"cannot create out_dir {out_dir}: {e} (set it in the config or with --out-dir)")
    fh = logging.FileHandler(out_dir / "run_log.txt", mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.setLevel(logging.INFO)
    t0 = time.time()
    try:
        (out_dir / "run_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        files = discover(root)
        usable, unusable = usable_ids(files)
        rng = random.Random(cfg["seed"])
        order = list(usable)
        rng.shuffle(order)
        if cfg.get("max_videos"):
            order = order[: int(cfg["max_videos"])]
        log.info("mode=%s discovered=%d usable=%d unusable=%d processing=%d",
                 cfg["mode"], len(files), len(usable), len(unusable), len(order))

        summary = {
            "mode": cfg["mode"], "seed": cfg["seed"], "generator_version": __version__,
            "videos": {"discovered": len(files), "usable": len(usable), "unusable": len(unusable),
                       "processed": 0, "failed": 0, "failed_detail": []},
            "boxes": {"annotated": 0, "malformed_xml": 0},
            "steps": {str(s): Counter() for s in (1, 2, 3, 5)},
            "kept": 0, "crops_written": 0, "kept_by_class": Counter(),
            "viewpoint": Counter(), "video_order": order,
        }
        removed = []
        for vid, miss in unusable:
            for name in miss:
                log.warning("missing %s file for video %s", name, vid)
            summary["steps"]["1"]["missing_file"] += 1
            removed.append({"video_id": vid, "track_id": "", "frame": "", "step": 1, "reason": "missing_file",
                            "label": "", "x": "", "y": "", "w": "", "h": "", "distance_m": "",
                            "note": "missing: " + ",".join(miss)})
        for vid in order:
            try:
                res = process_video(files[vid], cfg, out_dir, dry_run, summary, removed)
                summary["videos"]["processed"] += 1
                log.info("video %s: crops=%d tracks=%d fps=%.3f", vid, res["n_crops"], res["n_tracks"], res["fps"])
            except VideoError as e:
                reason = "calibration_mismatch" if str(e).startswith("calibration_mismatch") else "video_error"
                summary["steps"]["1"][reason] += 1
                summary["videos"]["failed"] += 1
                summary["videos"]["failed_detail"].append({"video_id": vid, "error": str(e)})
                removed.append({"video_id": vid, "track_id": "", "frame": "", "step": 1, "reason": reason,
                                "label": "", "x": "", "y": "", "w": "", "h": "", "distance_m": "",
                                "note": str(e)})
                log.error("video %s failed: %s", vid, e)

        with open(out_dir / "removed.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=REMOVED_FIELDS)
            wr.writeheader()
            wr.writerows(removed)
        summary["removed_total"] = len(removed)
        summary["kept_by_class"] = dict(summary["kept_by_class"])
        summary["viewpoint"] = dict(summary["viewpoint"])
        summary["steps"] = {k: dict(v) for k, v in summary["steps"].items()}
        summary["seconds"] = round(time.time() - t0, 1)
        with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
        log.info("done: kept=%d removed=%d failed_videos=%d (%.1fs)", summary["kept"], len(removed),
                 summary["videos"]["failed"], summary["seconds"])
        return summary
    finally:
        log.removeHandler(fh)
        fh.close()
