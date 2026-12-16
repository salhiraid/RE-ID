"""CVAT XML 1.1 annotations (annotation/<video_id>.xml), contract docs/PROBLEM_REID_V2.md section 5b.

Structure (checked on example/annotation/787.xml): <annotations><track id label source> with <box frame outside
occluded xtl ytl xbr ybr>. Boxes with outside="1" are not visible at that frame and are skipped. Track ids are the
annotation numbering, not the tracker's; they are never assumed equal.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

IOU_MIN = 0.5
Box = Tuple[float, float, float, float]  # x, y, w, h (top-left)
AnnBoxes = Dict[int, List[Tuple[str, Box]]]  # frame -> [(annotation track id, box)]


def parse_annotations(xml_text: str) -> AnnBoxes:
    out: AnnBoxes = {}
    for tr in ET.fromstring(xml_text).iter("track"):
        aid = tr.get("id")
        for bx in tr.iter("box"):
            if bx.get("outside") == "1":
                continue
            x1, y1, x2, y2 = (float(bx.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
            out.setdefault(int(bx.get("frame")), []).append((aid, (x1, y1, x2 - x1, y2 - y1)))
    return out


def load_annotations(path: Path) -> Optional[AnnBoxes]:
    """None if the file does not exist."""
    if not path.is_file():
        return None
    return parse_annotations(path.read_text(encoding="utf-8"))


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def annotation_id(anns: AnnBoxes, frame: int, box: Box) -> Optional[str]:
    """Annotation track id whose box at the same frame has the best IoU with box, if IoU >= IOU_MIN (ties: smaller id)."""
    cands = [(iou(box, ab), aid) for aid, ab in anns.get(frame, [])]
    cands = [c for c in cands if c[0] >= IOU_MIN]
    return max(cands, key=lambda c: (c[0], -int(c[1])))[1] if cands else None
