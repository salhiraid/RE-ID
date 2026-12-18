"""Config loading, optional ID filter CSV, and file discovery for the tracker/eval outputs and the videos."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Set

import yaml

EVAL_KINDS = ("list_associations", "significant_switchs", "swaps", "track")
VIDEO_EXTS = ("mp4", "avi", "mov")
REQUIRED_KEYS = ["eval_all", "out_dir"]
DEFAULTS = {"csv": None, "videos_dir": None, "window_frames": None, "crop_size": 224, "min_box_px": 32,
            "video_ids": None, "overwrite": False, "frame_base": 0, "algo_root": None, "tracking_dir": None,
            "dataset_version": 2, "candidates": True, "min_track_crops": 2, "annotation_dir": None,
            "calibration_dir": None, "problems_dir": None, "split_mixed_tracks": True, "min_segment_crops": 3,
            "resume": False}


def load_config(path: Path, dry_run: bool = False) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    for k in REQUIRED_KEYS:
        if k not in raw or not raw[k]:
            raise SystemExit(f"{path}: missing key {k!r}")
    cfg = {**DEFAULTS, **raw}
    cfg["dry_run"] = dry_run
    if not cfg["tracking_dir"] and not cfg["algo_root"]:
        raise SystemExit(f"{path}: give tracking_dir (tracking folder) or algo_root (tracking_all is read below it)")
    if int(cfg["crop_size"]) != 224:
        raise SystemExit("crop_size must be 224 (the kit loader checks 224x224 crops)")
    if int(cfg["dataset_version"]) not in (1, 2):
        raise SystemExit("dataset_version must be 1 (old problem_set, no candidates) or 2 (problem_set_v2)")
    cfg["dataset_version"] = int(cfg["dataset_version"])
    if cfg["window_frames"] is None:  # v1 default 30, v2 default 60
        cfg["window_frames"] = 30 if cfg["dataset_version"] == 1 else 60
    if int(cfg["window_frames"]) < 0:
        raise SystemExit("window_frames must be >= 0")
    if int(cfg["min_track_crops"]) < 1:
        raise SystemExit("min_track_crops must be >= 1")
    if int(cfg["min_segment_crops"]) < 1:
        raise SystemExit("min_segment_crops must be >= 1")
    if int(cfg["frame_base"]) not in (0, 1):
        raise SystemExit("frame_base must be 0 or 1")
    cfg["frame_base"] = int(cfg["frame_base"])
    return cfg


def tracking_folder(cfg: dict) -> Path:
    """tracking_dir if set (wins), else <algo_root>/tracking_all. Predictions are read by scan_tracking (flat or one level down)."""
    if cfg.get("tracking_dir"):
        return Path(cfg["tracking_dir"]).resolve()
    return (Path(cfg["algo_root"]) / "tracking_all").resolve()


def eval_folder(eval_all: Path) -> Path:
    """The folder with the per-video eval files: <eval_all>/all if that exists, else eval_all itself."""
    sub = eval_all / "all"
    return sub if sub.is_dir() else eval_all


def read_csv_ids(csv_path: Path) -> List[str]:
    """Sorted unique values of the `id` column. The file may start with a UTF-8 BOM. Other columns are ignored."""
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "id" not in reader.fieldnames:
            raise SystemExit(f"{csv_path}: column 'id' is required, got {reader.fieldnames}")
        ids = {(row["id"] or "").strip() for row in reader}
    return sorted(i for i in ids if i)


class TrackingScan(NamedTuple):
    index: Dict[str, List[Path]]   # video id -> prediction files (any layout)
    flat: int                      # prediction files found as <root>/<id>.txt
    subfolder: int                 # prediction files found as <root>/<folder>/<id>.txt
    timing_files_ignored: int      # .txt files whose stem has a dot (e.g. <id>.time.txt): not predictions


def scan_tracking(root: Path) -> TrackingScan:
    """Prediction files under root, in two layouts: flat <root>/<id>.txt and <root>/<folder>/<id>.txt.
    The video id is the file stem. A file is a prediction only if its stem has no dot; a stem with a dot
    (e.g. 549.time.txt, a timing file) is not a prediction and is only counted."""
    index: Dict[str, List[Path]] = {}
    flat = subfolder = timing = 0
    if not root.is_dir():
        return TrackingScan(index, 0, 0, 0)
    candidates = [(p, "flat") for p in sorted(root.glob("*.txt"))] + \
                 [(p, "subfolder") for p in sorted(root.glob("*/*.txt"))]
    for p, layout in candidates:
        if not p.is_file():
            continue
        if "." in p.stem:
            timing += 1
            continue
        index.setdefault(p.stem, []).append(p)
        if layout == "flat":
            flat += 1
        else:
            subfolder += 1
    return TrackingScan(index, flat, subfolder, timing)


def tracking_index(root: Path) -> Dict[str, List[Path]]:
    """Map video id -> prediction files (both layouts, see scan_tracking)."""
    return scan_tracking(root).index


def find_tracking_file(index: Dict[str, List[Path]], video_id: str) -> Optional[Path]:
    """Return the single tracking file for the video, None if absent. Several candidates is an error (raises)."""
    cands = index.get(video_id, [])
    if not cands:
        return None
    if len(cands) > 1:
        raise ValueError(f"video {video_id}: several tracking files {[str(c) for c in cands]}")
    return cands[0]


def find_eval_files(edir: Path, video_id: str) -> Dict[str, Optional[Path]]:
    """kind -> path (or None). Accepts `<id>.<kind>.txt` and `<id>_vehicle.<kind>.txt`; the _vehicle form wins if both exist."""
    res: Dict[str, Optional[Path]] = {k: None for k in EVAL_KINDS}
    if not edir.is_dir():
        return res
    for kind in EVAL_KINDS:
        plain = edir / f"{video_id}.{kind}.txt"
        veh = edir / f"{video_id}_vehicle.{kind}.txt"
        if veh.is_file():
            res[kind] = veh
        elif plain.is_file():
            res[kind] = plain
    return res


def eval_ids(edir: Path) -> Set[str]:
    """Video ids that have at least one eval file in the folder (the `_vehicle` suffix is removed)."""
    ids: Set[str] = set()
    if not edir.is_dir():
        return ids
    for p in edir.iterdir():
        if not p.is_file():
            continue
        for kind in EVAL_KINDS:
            suffix = f".{kind}.txt"
            if p.name.endswith(suffix):
                stem = p.name[: -len(suffix)]
                ids.add(stem[: -len("_vehicle")] if stem.endswith("_vehicle") else stem)
    return ids


def eval_kind_counts(edir: Path) -> Dict[str, int]:
    """Eval files per kind over the whole folder, for kinds the parsers do not read (not in EVAL_KINDS).
    File names are <id>.<kind>.txt or <id>_vehicle.<kind>.txt. Nothing is parsed; this only reports."""
    counts: Dict[str, int] = {}
    if not edir.is_dir():
        return counts
    for p in edir.iterdir():
        if not p.is_file() or not p.name.endswith(".txt"):
            continue
        parts = p.name[: -len(".txt")].split(".")
        if len(parts) != 2 or parts[1] in EVAL_KINDS:
            continue
        counts[parts[1]] = counts.get(parts[1], 0) + 1
    return dict(sorted(counts.items()))


def video_index(root: Path) -> Dict[str, Dict[str, List[Path]]]:
    """Video id -> files, in two levels: {"top": {...}, "sub": {...}}. Files are <root>/<id>.<ext> and <root>/<dir>/<id>.<ext>,
    ext matched case-insensitively among VIDEO_EXTS."""
    top: Dict[str, List[Path]] = {}
    sub: Dict[str, List[Path]] = {}
    if not root.is_dir():
        return {"top": top, "sub": sub}
    for p in sorted(root.iterdir()):
        if p.is_file() and p.suffix.lower().lstrip(".") in VIDEO_EXTS:
            top.setdefault(p.stem, []).append(p)
        elif p.is_dir():
            for q in sorted(p.iterdir()):
                if q.is_file() and q.suffix.lower().lstrip(".") in VIDEO_EXTS:
                    sub.setdefault(q.stem, []).append(q)
    return {"top": top, "sub": sub}


def find_video(index: Dict[str, Dict[str, List[Path]]], video_id: str) -> Optional[Path]:
    """Top-level file wins; else the one file in a subfolder; None if absent. Several candidates in one level is an error."""
    for level in ("top", "sub"):
        cands = index[level].get(video_id, [])
        if len(cands) > 1:
            raise ValueError(f"video {video_id}: several video files {[str(c) for c in cands]}")
        if cands:
            return cands[0]
    return None
