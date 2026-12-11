"""Input discovery (videos/annotations/calibration) and CVAT XML parsing. Input is untrusted: XML only, no eval."""
from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

log = logging.getLogger("dataset_generator")


@dataclass
class VideoFiles:
    video_id: str
    video: Optional[Path] = None
    annotation: Optional[Path] = None
    calibration: Optional[Path] = None

    def missing(self) -> list:
        return [name for name, p in (("video", self.video), ("annotation", self.annotation),
                                     ("calibration", self.calibration)) if p is None]


def discover(root: Path) -> dict:
    """Map video_id -> VideoFiles over the union of all three folders. Video extension is case-insensitive."""
    found: dict = {}

    def slot(vid):
        return found.setdefault(vid, VideoFiles(video_id=vid))

    vdir, adir, cdir = root / "videos", root / "annotations", root / "calibration"
    if vdir.is_dir():
        for p in sorted(vdir.iterdir()):
            if p.is_file() and p.suffix.lower() == ".mp4":
                slot(p.stem).video = p
    if adir.is_dir():
        for p in sorted(adir.glob("*.xml")):
            slot(p.stem).annotation = p
    if cdir.is_dir():
        for p in sorted(cdir.glob("*.xml")):
            slot(p.stem).calibration = p
    return found


def usable_ids(files: dict) -> tuple:
    """Return (usable video_ids sorted, list of (video_id, missing names) for unusable ones)."""
    usable, unusable = [], []
    for vid in sorted(files):
        miss = files[vid].missing()
        if miss:
            unusable.append((vid, miss))
        else:
            usable.append(vid)
    return usable, unusable


@dataclass
class Box:
    track_id: int
    label: str
    frame: int
    x: float
    y: float
    w: float
    h: float
    outside: bool
    occluded: bool
    keyframe: bool


@dataclass
class Annotations:
    tracks: dict = field(default_factory=dict)        # track_id -> {"label": str, "boxes": [Box]}
    malformed: int = 0
    ignore_boxes: dict = field(default_factory=dict)  # frame -> [ {x,y,w,h,label} ]


def _flag(s: Optional[str]) -> bool:
    return (s or "0").strip() in ("1", "true", "True")


def parse_cvat(path: Path, ignore_labels: set) -> Annotations:
    """Parse a CVAT video XML: <track id label><box frame xtl ytl xbr ybr occluded outside keyframe>."""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        raise ValueError(f"{path}: XML parse error: {e}") from e
    ign = {s.lower() for s in ignore_labels}
    out = Annotations()
    for tr in root.iter("track"):
        try:
            tid = int(tr.get("id"))
        except (TypeError, ValueError):
            out.malformed += 1
            continue
        label = (tr.get("label") or "").strip()
        is_ignore = label.lower() in ign
        if not is_ignore:
            out.tracks.setdefault(tid, {"label": label, "boxes": []})
        for bx in tr.iter("box"):
            try:
                frame = int(bx.get("frame"))
                xtl, ytl = float(bx.get("xtl")), float(bx.get("ytl"))
                xbr, ybr = float(bx.get("xbr")), float(bx.get("ybr"))
            except (TypeError, ValueError):
                out.malformed += 1
                continue
            if xbr <= xtl or ybr <= ytl:
                out.malformed += 1
                continue
            if is_ignore:
                out.ignore_boxes.setdefault(frame, []).append(
                    {"x": xtl, "y": ytl, "w": xbr - xtl, "h": ybr - ytl, "label": label})
                continue
            out.tracks[tid]["boxes"].append(Box(
                track_id=tid, label=label, frame=frame, x=xtl, y=ytl, w=xbr - xtl, h=ybr - ytl,
                outside=_flag(bx.get("outside")), occluded=_flag(bx.get("occluded")),
                keyframe=_flag(bx.get("keyframe"))))
    for t in out.tracks.values():
        t["boxes"].sort(key=lambda b: b.frame)
    return out
