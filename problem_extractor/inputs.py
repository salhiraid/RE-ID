"""Config loading, video CSV, and file discovery for the tracker/eval outputs."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import yaml

EVAL_KINDS = ("list_associations", "significant_switchs", "swaps", "track")
REQUIRED_KEYS = ["csv", "eval_all", "out_dir"]
DEFAULTS = {"window_frames": 30, "crop_size": 224, "min_box_px": 32, "video_ids": None, "overwrite": False,
            "frame_base": 0, "algo_root": None, "tracking_dir": None}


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
    if int(cfg["window_frames"]) < 0:
        raise SystemExit("window_frames must be >= 0")
    if int(cfg["crop_size"]) != 224:
        raise SystemExit("crop_size must be 224 (the kit loader checks 224x224 crops)")
    if int(cfg["frame_base"]) not in (0, 1):
        raise SystemExit("frame_base must be 0 or 1")
    cfg["frame_base"] = int(cfg["frame_base"])
    return cfg


def tracking_folder(cfg: dict) -> Path:
    """tracking_dir if set (wins), else <algo_root>/tracking_all. Both hold <folder>/<video_id>.txt one level down."""
    if cfg.get("tracking_dir"):
        return Path(cfg["tracking_dir"]).resolve()
    return (Path(cfg["algo_root"]) / "tracking_all").resolve()


def eval_folder(eval_all: Path) -> Path:
    """The folder with the per-video eval files: <eval_all>/all if that exists, else eval_all itself."""
    sub = eval_all / "all"
    return sub if sub.is_dir() else eval_all


@dataclass(frozen=True)
class VideoEntry:
    video_id: str
    video_file: Path


def read_video_csv(csv_path: Path) -> List[VideoEntry]:
    """CSV with columns `id` and `Video_file`. Relative Video_file paths are relative to the CSV's folder."""
    base = csv_path.parent
    out: List[VideoEntry] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"id", "Video_file"} <= set(reader.fieldnames):
            raise SystemExit(f"{csv_path}: columns 'id' and 'Video_file' are required, got {reader.fieldnames}")
        for row in reader:
            vid = (row["id"] or "").strip()
            vf = (row["Video_file"] or "").strip()
            if not vid:
                continue
            p = Path(vf)
            out.append(VideoEntry(vid, p if p.is_absolute() else (base / p)))
    return out


def tracking_index(root: Path) -> Dict[str, List[Path]]:
    """Map video id -> tracking txt files under <root>/<folder>/. The id is the longest numeric token of the stem."""
    index: Dict[str, List[Path]] = {}
    if not root.is_dir():
        return index
    for p in sorted(root.glob("*/*.txt")):
        toks = re.findall(r"\d+", p.stem)
        if not toks:
            continue
        vid = max(toks, key=len)
        index.setdefault(vid, []).append(p)
    return index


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
