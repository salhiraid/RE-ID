"""Loader for the vehicle crop dataset (spec sections 2-4).

Everything downstream (encoding, evaluation) works on the flat list of `CropRecord`
returned here. The loader reads `meta.json` only (never walks the crop folders), uses
`tracks[*].crops` only (never `rejected_crops`), and never writes under the dataset root.
"""
from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

CROP_SIZE = 224
OCCLUSION_OVERLAP_THRESHOLD = 0.3


@dataclass(frozen=True)
class CropRecord:
    crop_uid: str  # "<video_id>/<crop_file>", unique key joining embeddings and metadata
    video_id: str
    tracklet_id: str  # object id (one track of one video)
    identity_id: str  # GT label for same/different-vehicle pairs: the track's identity_id, else its tracklet_id (see _read_video)
    label: str
    frame: int
    timestamp_s: float
    path: Path  # absolute path to the JPEG
    pad_x: int
    pad_y: int
    bbox_wh: tuple
    position_xy: Optional[tuple]  # position_road_m[:2] if position_reliable else None
    distance_m: Optional[float]  # only if position_reliable
    azimuth_deg: Optional[float]
    view_bin: Optional[str]
    occluded: Optional[bool]  # occluded_annot or overlap_by_closer_box > 0.3; None ("unknown") if neither field is present
    occlusion_source: str  # "annotated" | "overlap" | "none" | "unknown"
    keypoints_visible: Optional[np.ndarray] = field(default=None, compare=False)  # None until keypoints exist
    quality: dict = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class VideoInfo:
    video_id: str
    site: Optional[str]
    country: Optional[str]
    orient: Optional[str]
    pov: Optional[str]
    time: Optional[str]
    calibration_available: bool
    n_crops_meta: int
    n_tracks_meta: int
    effective_fps: Optional[float]
    quality_params: Optional[dict]
    folder: Path
    tracks_without_identity: tuple = ()  # track ids with no identity_id (tracklet_id is used as the identity)
    tracks_without_ids: tuple = ()       # track ids with neither identity_id nor tracklet_id (a default id is used)
    old_view_angle: bool = False         # built with dataset_generator 0.1.0: view_azimuth_deg does not change while a car drives past


def _num(x):
    return None if x is None else float(x)


def parse_keypoints(crop: dict) -> Optional[np.ndarray]:
    """Return a boolean visibility array, or None if the crop has no keypoint information.

    A missing `keypoints` field means "unknown", never "nothing visible". This is the only
    place that knows the keypoint format; adapt it if the final format differs.
    """
    kp = crop.get("keypoints")
    if not kp:
        return None
    vis = kp.get("visible")
    if vis is not None:
        return np.asarray(vis, dtype=bool)
    pts = kp.get("points")
    if pts is None:
        return None
    thr = kp.get("visibility_threshold", 0.5)
    return np.asarray([p[2] >= thr for p in pts], dtype=bool)


def _norm_rel(p: str) -> str:
    """Crop paths may contain backslashes when built on Windows."""
    return p.replace("\\", "/").lstrip("/")


def _discover_videos(root: Path) -> list:
    vroot = root / "videos"
    if not vroot.is_dir():
        raise FileNotFoundError(f"{vroot} does not exist; is --data the dataset root?")
    return sorted(d.name for d in vroot.iterdir() if (d / "meta.json").is_file())


def _read_video(root: Path, video_id: str, labels, check_files: bool):
    folder = root / "videos" / video_id
    with open(folder / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("video_id", video_id) != video_id:
        raise ValueError(f"{folder}/meta.json video_id={meta.get('video_id')!r} does not match folder {video_id!r}")

    records, n_expected = [], 0
    no_identity, no_ids = [], []
    for tr in meta.get("tracks", []):  # kept tracks only; `rejected_crops` is never read
        if labels is not None and tr.get("label") not in labels:
            continue
        track_id = tr["track_id"]
        tracklet_id = tr.get("tracklet_id")
        if not tracklet_id:
            no_ids.append(track_id)
        tracklet_id = tracklet_id or f"{video_id}_{track_id}"
        identity_id = tr.get("identity_id")
        if not identity_id:          # GT identity = tracklet_id when the track has no identity_id (reported, never silent)
            no_identity.append(track_id)
            identity_id = tracklet_id
        for c in tr.get("crops", []):
            n_expected += 1
            rel = _norm_rel(c["crop_file"])
            if "rejected" in rel.split("/"):
                raise ValueError(f"{video_id}: kept crop points into a rejected folder: {rel}")
            path = folder / rel
            if check_files and not path.is_file():
                raise FileNotFoundError(f"{video_id}: missing crop file {path}")
            ct = c.get("crop_transform") or {}
            reliable = bool(c.get("position_reliable"))
            pos = c.get("position_road_m")
            annot = c.get("occluded_annot")
            overlap = c.get("overlap_by_closer_box")
            if annot is None and overlap is None:    # no occlusion information at all: "unknown", never "visible"
                occluded, occ_source = None, "unknown"
            else:
                occ_annot = bool(annot)
                overlap_occ = overlap is not None and float(overlap) > OCCLUSION_OVERLAP_THRESHOLD
                occluded = occ_annot or overlap_occ
                occ_source = "annotated" if occ_annot else ("overlap" if overlap_occ else "none")
            bw = c.get("bbox_wh") or [float("nan")] * 2
            records.append(CropRecord(
                crop_uid=f"{video_id}/{rel}",
                video_id=video_id,
                tracklet_id=tracklet_id,
                identity_id=identity_id,
                label=tr.get("label"),
                frame=int(c["frame"]),
                timestamp_s=float(c.get("timestamp_s") or 0.0),
                path=path.resolve() if check_files else path,
                pad_x=int(round(ct.get("pad_x") or 0)),
                pad_y=int(round(ct.get("pad_y") or 0)),
                bbox_wh=(float(bw[0]), float(bw[1])),
                position_xy=(float(pos[0]), float(pos[1])) if (reliable and pos is not None) else None,
                distance_m=_num(c.get("distance_m")) if reliable else None,
                azimuth_deg=_num(c.get("view_azimuth_deg")),
                view_bin=c.get("view_bin"),
                occluded=occluded,
                occlusion_source=occ_source,
                keypoints_visible=parse_keypoints(c),
                quality=dict(c.get("quality") or {}),
            ))

    cal = meta.get("calibration") or {}
    cp = meta.get("crop_params") or {}
    info = VideoInfo(
        video_id=video_id, site=meta.get("site"), country=meta.get("country"), orient=meta.get("orient"),
        pov=meta.get("pov"), time=meta.get("time"), calibration_available=bool(cal.get("available")),
        n_crops_meta=int(meta.get("n_crops", n_expected)), n_tracks_meta=int(meta.get("n_tracks", len(meta.get("tracks", [])))),
        effective_fps=_num(cp.get("effective_fps")), quality_params=meta.get("quality_params"), folder=folder,
        tracks_without_identity=tuple(no_identity), tracks_without_ids=tuple(no_ids),
        old_view_angle=cp.get("generator_version") == "0.1.0")
    if labels is None and info.n_crops_meta != len(records):
        raise ValueError(f"{video_id}: meta.json n_crops={info.n_crops_meta} but tracks list {len(records)} kept crops")
    return records, info


def load_dataset_with_info(root, video_ids: Optional[Iterable[str]] = None, labels: Optional[Sequence[str]] = None,
                           verbose: bool = True, check_files: bool = True, sample_images: int = 100, seed: int = 0):
    """Return (records, {video_id: VideoInfo}); records are in the canonical order."""
    root = Path(root)
    ids = sorted(set(video_ids)) if video_ids is not None else _discover_videos(root)
    labels = set(labels) if labels is not None else None
    records, infos = [], {}
    for vid in ids:
        if not (root / "videos" / vid / "meta.json").is_file():
            raise FileNotFoundError(f"video {vid!r} has no meta.json under {root / 'videos'}")
        recs, info = _read_video(root, vid, labels, check_files)
        records.extend(recs)
        infos[vid] = info
    records.sort(key=lambda r: (r.video_id, r.tracklet_id, r.frame, r.crop_uid))

    uids = [r.crop_uid for r in records]
    if len(set(uids)) != len(uids):
        raise ValueError("crop_uid is not unique")
    if check_files and records and sample_images:
        import cv2  # local import: the loader is otherwise numpy-only
        rng = random.Random(seed)
        for r in rng.sample(records, min(sample_images, len(records))):
            img = cv2.imread(str(r.path), cv2.IMREAD_COLOR)
            if img is None or img.shape != (CROP_SIZE, CROP_SIZE, 3):
                raise ValueError(f"{r.path}: expected {CROP_SIZE}x{CROP_SIZE}x3, got {None if img is None else img.shape}")
    for vid, info in infos.items():   # reported even when not verbose: a track with no identity silently changes the GT labels
        if info.tracks_without_ids:
            print(f"WARNING: {vid}: tracks {list(info.tracks_without_ids)} have neither identity_id nor tracklet_id; "
                  f"'{vid}_<track_id>' is used as their identity", file=sys.stderr)
    old = [vid for vid, info in infos.items() if info.old_view_angle]
    if old:
        print(f"WARNING: {len(old)} of {len(infos)} videos were built with dataset_generator 0.1.0, whose view_azimuth_deg is measured from the "
              f"camera's optical axis: their delta-azimuth bins are wrong. Run dataset_generator again (same crops, the templates stay valid)",
              file=sys.stderr)
    if verbose:
        _print_summary(records, infos)
        n_no_id = sum(len(i.tracks_without_identity) for i in infos.values())
        if n_no_id:
            print(f"NOTE: {n_no_id} track(s) have no identity_id: their tracklet_id is used as the GT identity", file=sys.stderr)
    return records, infos


def load_dataset(root, video_ids: Optional[Iterable[str]] = None, labels: Optional[Sequence[str]] = None, **kw) -> list:
    """Flat list of kept crops sorted by (video_id, tracklet_id, frame): the canonical order."""
    return load_dataset_with_info(root, video_ids, labels, **kw)[0]


def group_by_video(records: Sequence[CropRecord]) -> dict:
    out: dict = {}
    for r in records:
        out.setdefault(r.video_id, []).append(r)
    return out


def _print_summary(records, infos, file=None):
    file = file or sys.stderr
    print(f"{'video_id':<40} {'tracklets':>9} {'crops':>7} {'pos_ok':>7} {'azimuth':>7} {'keypts':>7}", file=file)
    tot = np.zeros(5, dtype=np.int64)
    for vid, recs in group_by_video(records).items():
        row = np.array([len({r.tracklet_id for r in recs}), len(recs), sum(r.position_xy is not None for r in recs),
                        sum(r.azimuth_deg is not None for r in recs), sum(r.keypoints_visible is not None for r in recs)])
        tot += row
        print(f"{vid[:40]:<40} {row[0]:>9} {row[1]:>7} {row[2]:>7} {row[3]:>7} {row[4]:>7}", file=file)
    print(f"{'TOTAL (' + str(len(infos)) + ' videos)':<40} {tot[0]:>9} {tot[1]:>7} {tot[2]:>7} {tot[3]:>7} {tot[4]:>7}", file=file)
