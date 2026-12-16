"""Parsers for the eval_all outputs and the tracker prediction file (ported from the spec, formats fixed there).

All functions take text (or a path) and return plain Python structures. Malformed lines are skipped and counted
in the returned `bad_lines` where it is relevant, never silently.
"""
from __future__ import annotations

import ast
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Set, Tuple

# ---- association maps -------------------------------------------------------------------------
_ASSOC_LINE = re.compile(r"\{([^{}]*)\}\s*,\s*\{([^{}]*)\}")
_SWITCH_LINE = re.compile(r"^\s*(\d+)\s*:\s*(\d+)\s*-->\s*(\d+)")
_QUOTED_SWAP = re.compile(r'"[^"]*"\s+(\d+)\s+(\d+)(?!\d)')  # every record on a line
_TRACK_PATTERNS = {
    "missed_cov": re.compile(r"Recall Missed GT ids \(due to coverage\)\s*:(.*)$"),
    "missed_init": re.compile(r"Recall Missed GT ids \(due to late init\)\s*:(.*)$"),
    "missed_ss": re.compile(r"Recall Missed GT ids \(due to Switch/Swap\)\s*:(.*)$"),
    "missed_ss_count": re.compile(r"Number of missed GT ids \(due to Switch/Swap\)\s*:(\d+)"),
    "precision": re.compile(r"(?:Precision problematic Hypothesis ids|Precision False hypo ids)\s*:(.*)$"),
}


def _int_set(text: str) -> Set[int]:
    out: Set[int] = set()
    for tok in text.split(","):
        tok = tok.strip()
        if tok:
            out.add(int(tok))
    return out


def parse_associations(text: str) -> Tuple[Dict[int, Set[int]], Dict[int, Set[int]], int]:
    """`({H}, {G})` lines -> (hypo->GT map, GT->hypo map, number of bad lines)."""
    h2g: Dict[int, Set[int]] = defaultdict(set)
    g2h: Dict[int, Set[int]] = defaultdict(set)
    bad = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        m = _ASSOC_LINE.search(line)
        if m is None:
            bad += 1
            continue
        hyps, gts = _int_set(m.group(1)), _int_set(m.group(2))
        for h in hyps:
            h2g[h].update(gts)
        for g in gts:
            g2h[g].update(hyps)
    return dict(h2g), dict(g2h), bad


def parse_switches(text: str) -> Tuple[List[Tuple[int, int, int]], int]:
    """`K: h1-->h2` lines -> ([(K, h1, h2)], bad lines)."""
    events, bad = [], 0
    for line in text.splitlines():
        if not line.strip():
            continue
        m = _SWITCH_LINE.match(line)
        if m is None:
            bad += 1
            continue
        events.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    return events, bad


def parse_swaps(text: str) -> List[Tuple[int, int]]:
    """Swap events as (frame, hypo id), deduplicated, in file order.

    Accepted forms (any one per file, detected per line):
      - quoted filename blocks: `"name" frame hypo`; lines starting with % are comments
      - a Python dict literal (text starting with `{`): values are sequences of (frame, hypo) pairs
      - free lines: first integer = frame, remaining integers = hypo ids
    """
    stripped = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("%"))
    if stripped.lstrip().startswith("{"):
        return _dedupe(_swaps_from_dict(ast.literal_eval(stripped.strip())))
    out: List[Tuple[int, int]] = []
    for line in stripped.splitlines():
        if not line.strip():
            continue
        recs = _QUOTED_SWAP.findall(line)
        if recs:
            out.extend((int(f), int(h)) for f, h in recs)
            continue
        ints = [int(t) for t in re.findall(r"-?\d+", line)]
        if len(ints) >= 2:
            out.extend((ints[0], h) for h in ints[1:])
    return _dedupe(out)


def _swaps_from_dict(obj) -> List[Tuple[int, int]]:
    if not isinstance(obj, dict):
        raise ValueError("swaps dict literal must be a dict")
    out: List[Tuple[int, int]] = []
    for value in obj.values():
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"swaps dict value must be a list of (frame, hypo) pairs, got {type(value).__name__}")
        for pair in value:
            if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                raise ValueError(f"swaps dict entry must be a (frame, hypo) pair, got {pair!r}")
            out.append((int(pair[0]), int(pair[1])))
    return out


def _dedupe(items):
    seen, out = set(), []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out


def parse_track_summary(text: str) -> dict:
    """Tracker summary lines -> {missed_cov, missed_init, missed_ss: list[int], missed_ss_count: int|None, precision: list[int]}.

    `precision` is the union of the two accepted wordings. Lists are ';'-separated integers.
    """
    res = {"missed_cov": [], "missed_init": [], "missed_ss": [], "missed_ss_count": None, "precision": []}
    for line in text.splitlines():
        for key, pat in _TRACK_PATTERNS.items():
            m = pat.search(line)
            if m is None:
                continue
            if key == "missed_ss_count":
                res[key] = int(m.group(1))
                continue
            ids = [int(t) for t in m.group(1).split(";") if t.strip()]
            dest = res[key]
            for i in ids:
                if i not in dest:
                    dest.append(i)
            break
    return res


N_KEYPOINTS = 31


class Pred(NamedTuple):
    """One tracker prediction. x, y is the top-left corner (MOT convention, assumed; see docs).
    visible: 31 keypoint flags (visibility != 0); vel: vx, vy, svx, svy. Both None when the line is short."""
    x: float
    y: float
    w: float
    h: float
    score: float
    category: str
    visible: Optional[Tuple[bool, ...]] = None
    vel: Optional[Tuple[float, float, float, float]] = None


def _keypoints_and_velocity(parts: List[str]) -> Tuple[Optional[tuple], Optional[tuple]]:
    """Columns 10..102 (31 keypoint triples x y visibility) and 103..106 (vx vy svx svy); (None, None) unless exactly 107 columns."""
    if len(parts) != 107:
        return None, None
    visible = tuple(float(parts[12 + 3 * k]) != 0 for k in range(N_KEYPOINTS))
    return visible, tuple(float(v) for v in parts[103:107])


def parse_tracking(text: str, frame_base: int = 0) -> Tuple[Dict[int, Dict[int, Pred]], int]:
    """Tracker predictions -> ({track_id: {frame: Pred}}, bad lines).

    Line shape (whitespace separated, 107 columns in the real export; see docs/PROBLEM_REID_V2.md section 1):
      frame id x y w h score category -3.4e38 -1 [31 keypoint triples x y visibility] vx vy svx svy
    Columns 0-5 are frame, id, x, y, w, h; column 6 is the score (must be a number), column 7 the category (kept as
    text). Columns 8-9 are ignored. A line that is not exactly 107 columns keeps its first 8 columns, gives keypoints
    and velocity as None, and is counted in the bad lines.
    Lines starting with # are comments. `frame_base` 1 shifts frames by -1 to 0-based indices. If a track has two
    boxes in one frame, the first one is kept. Frames that become negative are counted as bad lines.
    """
    boxes: Dict[int, Dict[int, Pred]] = defaultdict(dict)
    bad = 0
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 8:
            bad += 1
            continue
        try:
            frame, tid = int(float(parts[0])) - frame_base, int(float(parts[1]))
            x, y, w, h, score = (float(v) for v in parts[2:7])
            visible, vel = _keypoints_and_velocity(parts)
        except ValueError:
            bad += 1
            continue
        if frame < 0:
            bad += 1
            continue
        if visible is None:  # not 107 columns: the box is kept, keypoints and velocity unknown, counted as bad
            bad += 1
        boxes[tid].setdefault(frame, Pred(x, y, w, h, score, parts[7], visible, vel))
    return dict(boxes), bad


def read_text(path: Optional[Path]) -> Optional[str]:
    if path is None or not Path(path).is_file():
        return None
    return Path(path).read_text(encoding="utf-8", errors="replace")
