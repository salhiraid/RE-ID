"""Track dataset (stage 1): every tracked box of every frame of every video, as a reid_eval_kit dataset.

  python -m problem_extractor.track_dataset --config <yaml>

Output: <out_dir>/track_set/videos/<id>/meta.json and crops/<hypo>/<frame>.jpg, the layout that reid_eval_kit reads
(reid_eval_kit/DATASET_FORMAT.md). A tracker hypothesis is one track (track_id = hypo id, tracklet_id = <id>_<hypo>), unless
split_mixed_tracks is on and its labels change: then one track per label run (<hypo>_s<k>), the crops stay in crops/<hypo>/.
meta.json has "track_set_version" 2, "window_frames" (the event window of the history / events) and "site" = the video id (the track set has no real site information; one site per video keeps the kit's
site-level variants from pooling crops of different videos). With resume (config key or --resume) an existing track_set is
kept, a video with a meta.json is skipped, and any other video is rebuilt in place; summary.json is rebuilt from all meta.json.
Each crop lists the swap/switch problems it belongs to (events) and meta.json lists the problems of the video, with the
history of each involved hypothesis and an event_check of the labels (problem_extractor.event_check), and "problems_version".
--refresh-events rewrites only events / problems / summary of an existing track set from the current problems.json
(docs/FULL_EVAL.md section 3.3). See docs/FULL_EVAL.md section 3.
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
from itertools import groupby
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2

from dataset_generator.calib import CalibrationError, Parameters, Plane, load_calibration, zopen
from dataset_generator.geometry import ground_fraction, ground_point_px, is_cut_by_edge, letterbox_crop

from .annotations import annotation_id, load_annotations
from . import event_check
from .crops import CROP_TYPES, JPEG_QUALITY, history_lo, kalman_box, keypoint_meta, lost_frames, track_identity
from .inputs import find_tracking_file, find_video, load_config, tracking_folder, tracking_index, video_index
from .parsers import Pred, parse_tracking, read_text
from .pipeline import check_out_dir
from .problems import PROBLEMS_VERSION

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


def label_runs(crops: List[dict], min_crops: int) -> List[List[dict]]:
    """Split the crops of one hypothesis (sorted by frame) into runs of one GT label (docs/FULL_EVAL.md 3.1).
    Unlabelled crops join the previous run (the next one at the start). While a run is shorter than min_crops and several
    runs remain, the shortest run (ties: leftmost) is merged into its longer neighbour (ties: the previous one); then
    neighbouring runs of the same label are joined. Crop labels are kept."""
    labels, cur = [], None
    for c in crops:
        cur = c["identity_id"] if c["identity_id"] is not None else cur
        labels.append(cur)
    first = next((lab for lab in labels if lab is not None), None)
    labels = [first if lab is None else lab for lab in labels]  # leading unlabelled crops: the next run
    runs = [[lab, [c for _, c in grp]] for lab, grp in groupby(zip(labels, crops), key=lambda lc: lc[0])]
    while len(runs) > 1 and min(len(r[1]) for r in runs) < min_crops:
        i = min(range(len(runs)), key=lambda k: (len(runs[k][1]), k))
        j = i - 1 if i > 0 and (i == len(runs) - 1 or len(runs[i - 1][1]) >= len(runs[i + 1][1])) else i + 1
        runs[j][1] = runs[i][1] + runs[j][1] if j > i else runs[j][1] + runs[i][1]
        del runs[i]
    joined: List[list] = []
    for lab, cs in runs:
        if joined and joined[-1][0] == lab:
            joined[-1][1] += cs
        else:
            joined.append([lab, cs])
    return [cs for _, cs in joined]


def crop_events(problems: List[dict], window: int) -> Tuple[Dict[int, List[dict]], Dict[int, List[dict]]]:
    """Swap / switch problems with an event frame, indexed by involved hypothesis (history) and by event frame (candidate)."""
    by_hypo: Dict[int, List[dict]] = {}
    by_frame: Dict[int, List[dict]] = {}
    for p in problems:
        if p["type"] in CROP_TYPES and p["frame"] is not None:
            for h in p["hypo_ids"]:
                by_hypo.setdefault(h, []).append(p)
            by_frame.setdefault(p["frame"], []).append(p)
    return by_hypo, by_frame


def events_of(h: int, frame: int, index, window: int) -> List[dict]:
    """The events of one crop: role history inside the window of a problem of h, role candidate at T for other hypotheses."""
    by_hypo, by_frame = index
    ev = [{"problem_id": p["problem_id"], "type": p["type"], "role": "history", "event_frame": p["frame"],
           "offset": frame - p["frame"]} for p in by_hypo.get(h, [])
          if history_lo(p, window) <= frame <= p["frame"] + window]
    ev += [{"problem_id": p["problem_id"], "type": p["type"], "role": "candidate", "event_frame": p["frame"],
            "offset": 0} for p in by_frame.get(frame, []) if h not in p["hypo_ids"]]
    return ev


def label_boxes(problems: List[dict], tracking: Dict[int, Dict[int, Pred]], anns: dict) -> Dict[int, List[Tuple[int, Optional[str]]]]:
    """hypothesis -> [(frame, annotation id by IoU >= 0.5 or None)] over ALL its tracked boxes (also those too small / cut by the edge, which
    have no crop: the label only needs the annotation), for the hypotheses of the swap / switch problems with a frame."""
    hyp = {h for p in problems if p["type"] in CROP_TYPES and p["frame"] is not None for h in p["hypo_ids"]}
    return {h: [(f, annotation_id(anns, f, (b.x, b.y, b.w, b.h))) for f, b in sorted(tracking.get(h, {}).items())] for h in hyp}


def video_problems(problems: List[dict], tracking: Dict[int, Dict[int, Pred]], window: int,
                   crops_of: Optional[Dict[int, list]] = None) -> List[dict]:
    """The problems of the video for meta.json; swap / switch with a frame get the history of each involved hypothesis
    and the event_check of the labels (crops_of = label_boxes)."""
    out = []
    for p in problems:
        e = {k: p[k] for k in ("problem_id", "type", "frame", "hypo_ids", "gt_ids")}
        e["note"] = p.get("note")
        if p["type"] == "swap":
            e["last_old_frame"] = p.get("last_old_frame")
        if p["type"] in CROP_TYPES and p["frame"] is not None:
            t, lo, hist = p["frame"], history_lo(p, window), {}
            for h in p["hypo_ids"]:
                track = tracking.get(h, {})
                frames = sorted(track)
                hist[str(h)] = {"kalman_pred_box": kalman_box(track, frames, t),
                                "lost_frames": lost_frames(frames, lo, t + window),
                                "frames_with_box": [f for f in frames if lo <= f <= t + window]}
            e["history"] = hist
            if crops_of is not None:
                e["event_check"] = event_check.check_event(p, lambda h: crops_of.get(h, []))
        out.append(e)
    return out


REFRESH_HINT = "python -m problem_extractor.track_dataset --config <config.yaml> --refresh-events"
PROBLEMS_HINT = "python -m problem_extractor --config <config.yaml> --dry_run"


def load_problems(problems_dir: Path, vid: str) -> List[dict]:
    path = problems_dir / vid / "problems.json"
    if not path.is_file():
        log.warning("%s: no %s; no events and an empty problems list for this video", vid, path)
        return []
    problems = json.loads(path.read_text(encoding="utf-8"))
    if any(p.get("problems_version") != PROBLEMS_VERSION for p in problems):
        raise SystemExit(f"{path} is not problems_version {PROBLEMS_VERSION} (a swap was one problem per swaps-file entry, "
                         f"two per event). Regenerate it first: {PROBLEMS_HINT} (rewrites <out_dir>/problems/<id>/problems.json)")
    return problems


def build_video(vid: str, video_file: Path, tracking: dict, anns: dict, occ: dict, cal_path: Optional[Path],
                cfg: dict, root: Path, problems: Optional[List[dict]] = None) -> dict:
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
    window, split, min_seg = int(cfg["window_frames"]), bool(cfg.get("split_mixed_tracks", True)), int(cfg.get("min_segment_crops", 3))
    problems = problems or []
    ev_index = crop_events(problems, window)
    tracks, labels, n_split = [], Counter(), 0
    for h in sorted(kept):
        crops = sorted(kept[h], key=lambda c: c["frame"])
        for c in crops:
            labels[c["label_source"]] += 1
            c["events"] = events_of(h, c["frame"], ev_index, window)
        runs = label_runs(crops, min_seg) if split else [crops]
        n_split += len(runs) > 1
        for k, run_crops in enumerate(runs, 1):
            tid = f"{h}_s{k}" if len(runs) > 1 else str(h)
            ident = track_identity([c["identity_id"] for c in run_crops])
            tr = {"track_id": tid, "hypo_id": h, "tracklet_id": f"{vid}_{tid}", "identity_id": ident,
                  "label_source": "annotation_iou" if ident is not None else "unlabelled", "crops": run_crops}
            if len(runs) > 1:
                tr["segment"] = {"index": k, "n_segments": len(runs)}
            tracks.append(tr)
    return {
        "video_id": vid, "site": vid, "track_set_version": 2, "window_frames": window, "split_mixed_tracks": split, "n_hypotheses": len(kept),
        "n_split_hypotheses": n_split, "n_crops": sum(len(t["crops"]) for t in tracks), "n_tracks": len(tracks),
        "tracks": tracks, "problems_version": PROBLEMS_VERSION,
        "problems": video_problems(problems, tracking, window, label_boxes(problems, tracking, anns)),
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
    resume = bool(cfg.get("resume"))
    if root.exists() and not resume:
        if not cfg["overwrite"]:
            raise SystemExit(f"{root} exists and overwrite is false; set overwrite: true or a new out_dir")
        shutil.rmtree(root)
    index = tracking_index(tracking_folder(cfg))
    vindex = video_index(Path(cfg["videos_dir"]).resolve())
    ids = sorted(cfg["video_ids"] or index)
    cal_dir = Path(cfg["calibration_dir"]).resolve() if cfg.get("calibration_dir") else None
    ann_dir = Path(cfg["annotation_dir"]).resolve() if cfg.get("annotation_dir") else None
    problems_dir = Path(cfg["problems_dir"]).resolve() if cfg.get("problems_dir") else out / "problems"
    summary: Dict[str, dict] = {"videos": {}, "missing_video": [], "errors": {}, "no_tracking": []}
    for vid in ids:
        if resume and (root / "videos" / vid / "meta.json").is_file():
            log.info("%s: meta.json exists, skipped (resume)", vid)
            continue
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
            meta = build_video(vid, video, tracking, anns, occ, cal_path, cfg, root / "videos" / vid,
                               load_problems(problems_dir, vid))
        except (CalibrationError, RuntimeError, ValueError) as e:
            summary["errors"][vid] = str(e)
            log.error("%s: %s", vid, e)
            continue
        meta["bad_tracking_lines"] = bad
        (root / "videos" / vid).mkdir(parents=True, exist_ok=True)
        tmp = root / "videos" / vid / "meta.json.tmp"  # meta.json marks a finished video: never leave it half written
        tmp.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        tmp.replace(root / "videos" / vid / "meta.json")
    return write_summary(root, summary)


def write_summary(root: Path, summary: dict) -> dict:
    """Rebuild summary.json from every finished video (meta.json), also those of an earlier resumed run."""
    ec = event_check.counts([])
    for mp in sorted((root / "videos").glob("*/meta.json")):
        m = json.loads(mp.read_text(encoding="utf-8"))
        vc = event_check.counts(m["problems"])
        ec = event_check.merge(ec, vc)
        summary["videos"][m["video_id"]] = {
            "n_crops": m["n_crops"], "n_tracks": m["n_tracks"], "n_hypotheses": m["n_hypotheses"],
            "n_split_hypotheses": m["n_split_hypotheses"], "n_problems": len(m["problems"]),
            "calibration_available": m["calibration"]["available"], "bad_tracking_lines": m.get("bad_tracking_lines"),
            "event_check": vc}
    summary["n_crops"] = sum(v["n_crops"] for v in summary["videos"].values())
    summary["n_tracks"] = sum(v["n_tracks"] for v in summary["videos"].values())
    summary["problems_version"] = PROBLEMS_VERSION
    summary["event_check"] = ec
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def stale_videos(root: Path) -> List[str]:
    """Videos of a track set whose meta.json was not written with the current problems_version."""
    return [mp.parent.name for mp in sorted((root / "videos").glob("*/meta.json"))
            if json.loads(mp.read_text(encoding="utf-8")).get("problems_version") != PROBLEMS_VERSION]


def refresh_events(cfg: dict) -> dict:
    """Rewrite events (of every crop), problems (history, event_check) and the summary of an existing track set from the
    current problems.json, the tracking files and the annotations (config as for the build). crops/, tracks, crop_uid and identities are not touched, so the templates
    stay valid. meta.json is replaced atomically, video by video."""
    out = Path(cfg["out_dir"]).resolve()
    check_out_dir(out)
    root = out / "track_set"
    metas = sorted((root / "videos").glob("*/meta.json"))
    if not metas:
        raise SystemExit(f"{root} has no videos/*/meta.json: nothing to refresh")
    index = tracking_index(tracking_folder(cfg))
    problems_dir = Path(cfg["problems_dir"]).resolve() if cfg.get("problems_dir") else out / "problems"
    ann_dir = Path(cfg["annotation_dir"]).resolve() if cfg.get("annotation_dir") else None   # labels of the event check, as in the build
    jobs = []
    for mp in metas:   # check everything before the first write
        vid = mp.parent.name
        tf = find_tracking_file(index, vid)
        if tf is None:
            raise SystemExit(f"{vid}: no tracking file; cannot refresh (config tracking folder / frame_base as for the track set)")
        if not (problems_dir / vid / "problems.json").is_file():
            raise SystemExit(f"{vid}: no {problems_dir / vid / 'problems.json'}; regenerate the problems first: {PROBLEMS_HINT}")
        jobs.append((mp, vid, tf, load_problems(problems_dir, vid)))
    n_events = 0
    for mp, vid, tf, problems in jobs:
        meta = json.loads(mp.read_text(encoding="utf-8"))
        tracking, _ = parse_tracking(read_text(tf) or "", cfg["frame_base"])
        anns = (load_annotations(ann_dir / f"{vid}.xml") if ann_dir else None) or {}
        window = int(meta["window_frames"])
        ev_index = crop_events(problems, window)
        for tr in meta["tracks"]:
            for c in tr["crops"]:
                c["events"] = events_of(tr["hypo_id"], c["frame"], ev_index, window)
                n_events += len(c["events"])
        meta["problems"] = video_problems(problems, tracking, window, label_boxes(problems, tracking, anns))
        meta["problems_version"] = PROBLEMS_VERSION
        tmp = mp.with_name("meta.json.tmp")
        tmp.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        tmp.replace(mp)
        log.info("%s: events refreshed (%d problems)", vid, len(meta["problems"]))
    summary = {"videos": {}, "missing_video": [], "errors": {}, "no_tracking": []}
    old = root / "summary.json"
    if old.is_file():   # keep what a refresh does not recompute
        prev = json.loads(old.read_text(encoding="utf-8"))
        summary.update({k: prev[k] for k in ("missing_video", "errors", "no_tracking") if k in prev})
    return write_summary(root, summary)


def counts_line(s: dict) -> str:
    return event_check.counts_lines(s["event_check"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="problem_extractor.track_dataset")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--resume", action="store_true", help="keep an existing track_set; skip videos that have a meta.json")
    ap.add_argument("--refresh-events", action="store_true",
                    help="rewrite only events / problems / summary of an existing track_set from the current problems.json "
                         "(crops, tracks and templates stay valid)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    cfg = load_config(args.config)
    cfg["resume"] = cfg["resume"] or args.resume
    s = refresh_events(cfg) if args.refresh_events else run(cfg)
    print(f"videos={len(s['videos'])} tracks={s['n_tracks']} crops={s['n_crops']} "
          f"errors={len(s['errors'])} out={Path(cfg['out_dir']).resolve() / 'track_set'}")
    print(counts_line(s))
    for pid in s["event_check"]["swap"]["no_change_ids"]:
        print(f"swap without label change at T: {pid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
