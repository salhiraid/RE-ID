#!/usr/bin/env python3
"""Draw tracker problems on the videos: swaps, switches, misses and precision problems.

Inputs (no CSV needed):
  --tracking_dir  folder with the tracker predictions, flat (<id>.txt) or one subfolder per run (<folder>/<id>.txt).
                  Files like <id>.time.txt are ignored.
  --eval_all      folder with the per-video eval files <id>_vehicle.<kind>.txt (an all/ subfolder is used if present).
  --videos_dir    folder with the videos, found by id: <id>.mp4 / .avi / .mov (top level or one subfolder down).
  --out_root      output folder (videos/ and json/ are written inside it).

Example:
  python tools/visualize_problems.py --tracking_dir /path/Tracks/FHD --eval_all /path/eval_all/all \
      --videos_dir /path/videos --out_root /path/viz --draw_mode affected_only

Colours and labels:
  MSS red (missed GT, switch/swap), MC yellow (missed, coverage), MI cyan (missed, late init),
  PM green (precision problem hypothesis), SP orange (swap), ST blue (switch).
Based on the visualizer written for the study; the CSV, the Windows output folder and
matplotlib.cm.get_cmap (removed in matplotlib 3.9) were replaced.
"""
import argparse
import csv
import json
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import matplotlib

VIDEO_EXTS = (".mp4", ".avi", ".mov")
TIMING_SUFFIX = ".time"


def _colormap(name: str):
    try:
        return matplotlib.colormaps[name]
    except (AttributeError, KeyError):
        import matplotlib.cm as cm
        return cm.get_cmap(name)


def safe_int(x, default=None):
    try:
        return int(x)
    except Exception:
        try:
            return int(float(x))
        except Exception:
            return default


def log(msg: str):
    print(msg, flush=True)


def color_from_cmap(track_id: int, cmap_name: str = "tab20") -> Tuple[int, int, int]:
    h = (track_id * 2654435761) & 0xFFFFFFFF
    t = (h % 1000000) / 1000000.0
    r, g, b, _a = _colormap(cmap_name)(t)
    return (int(b * 255), int(g * 255), int(r * 255))  # BGR


# ============================================================
# Discovery
# ============================================================
def scan_tracking(root: Path) -> Dict[str, Path]:
    """id -> prediction file. Flat <root>/<id>.txt and one level <root>/<folder>/<id>.txt.
    Stems with a dot (e.g. <id>.time.txt) are ignored. An id found twice is an error."""
    found: Dict[str, List[Path]] = defaultdict(list)
    for p in list(root.glob("*.txt")) + list(root.glob("*/*.txt")):
        if not p.is_file() or "." in p.stem:
            continue
        found[p.stem].append(p)
    dup = {k: v for k, v in found.items() if len(v) > 1}
    if dup:
        for k, v in sorted(dup.items()):
            log(f"[ERROR] id {k}: several prediction files {[str(x) for x in v]}; skipped")
    return {k: v[0] for k, v in found.items() if len(v) == 1}


def normalize_eval_root(p: Path) -> Path:
    if (p / "all").is_dir():
        return (p / "all").resolve()
    return p.resolve()


def split_eval_filename(file_path: Path) -> Tuple[str, str]:
    stem = file_path.stem
    suffixes = [(".list_associations", "assoc"), (".significant_switchs", "switchs"),
                (".swaps", "swaps"), (".track", "track")]
    for suf, metric in suffixes:
        if stem.endswith(suf):
            base = stem[:-len(suf)]
            if base.endswith("_vehicle"):
                base = base[:-len("_vehicle")]
            return base, metric
    if "." in stem:
        base, metric = stem.rsplit(".", 1)
        if base.endswith("_vehicle"):
            base = base[:-len("_vehicle")]
        return base, metric
    return stem, "unknown"


def build_eval_index(eval_root: Path) -> Dict[str, Dict[str, Optional[Path]]]:
    by_id: Dict[str, Dict[str, Optional[Path]]] = {}
    for p in sorted(eval_root.glob("*.txt")):
        base, metric = split_eval_filename(p)
        entry = by_id.setdefault(base, {"assoc": None, "switchs": None, "swaps": None, "track": None})
        if metric in entry and entry[metric] is None:
            entry[metric] = p
    return by_id


def find_video(videos_dir: Path, vid: str) -> Optional[Path]:
    hits = []
    for ext in VIDEO_EXTS:
        hits += [p for p in videos_dir.glob(f"{vid}{ext}") if p.is_file()]
        hits += [p for p in videos_dir.glob(f"*/{vid}{ext}") if p.is_file()]
        hits += [p for p in videos_dir.glob(f"{vid}{ext.upper()}") if p.is_file()]
        hits += [p for p in videos_dir.glob(f"*/{vid}{ext.upper()}") if p.is_file()]
    hits = sorted(set(hits))
    top = [p for p in hits if p.parent == videos_dir]
    if len(top) == 1:
        return top[0]
    if len(top) == 0 and len(hits) == 1:
        return hits[0]
    if hits:
        log(f"[WARN] id {vid}: several videos match, first used: {[str(h) for h in hits]}")
        return hits[0]
    return None


# ============================================================
# Parsers (formats as in the study's visualizer)
# ============================================================
LINE_ASSOC_RE = re.compile(r"\(\{([^}]*)\},\s*\{([^}]*)\}\)")
TRACK_PAT = {
    "miss_cov": r"Recall Missed GT ids \(due to coverage\)\s*:(.*)$",
    "miss_init": r"Recall Missed GT ids \(due to late init\)\s*:(.*)$",
    "miss_ss": r"Recall Missed GT ids \(due to Switch/Swap\)\s*:(.*)$",
    "miss_ss_count": r"Number of missed GT ids \(due to Switch/Swap\)\s*:(\d+)\s*$",
    "precision_miss_hyp": r"(?:Precision problematic Hypothesis ids|Precision False hypo ids)\s*:(.*)$",
}
SWITCH_LINE_RE = re.compile(r"^\s*(\d+)\s*:\s*(\d+)\s*-->\s*(\d+)\s*$")
FNAME_RE = re.compile(r'"([^"]+)"')


def parse_brace_ints(s: str) -> Set[int]:
    out = set()
    for part in (s or "").split(","):
        v = safe_int(part.strip())
        if v is not None:
            out.add(v)
    return out


def parse_semicolon_ints(s: str) -> Set[int]:
    out = set()
    for part in (s or "").split(";"):
        v = safe_int(part.strip())
        if v is not None:
            out.add(v)
    return out


def parse_list_associations(path: Optional[Path]) -> dict:
    hypo_to_gt: Dict[int, Set[int]] = {}
    gt_to_hypo: Dict[int, Set[int]] = {}
    if not path or not path.exists():
        return {"hypo_to_gt": hypo_to_gt, "gt_to_hypo": gt_to_hypo}
    for m in LINE_ASSOC_RE.finditer(path.read_text(encoding="utf-8", errors="replace")):
        hyps = parse_brace_ints(m.group(1))
        gts = parse_brace_ints(m.group(2))
        for h in hyps:
            hypo_to_gt.setdefault(h, set()).update(gts)
        for g in gts:
            gt_to_hypo.setdefault(g, set()).update(hyps)
    return {"hypo_to_gt": hypo_to_gt, "gt_to_hypo": gt_to_hypo}


def parse_track_txt(path: Optional[Path]) -> dict:
    out = {"miss_cov_gt": set(), "miss_init_gt": set(), "miss_ss_gt": set(),
           "miss_ss_count": 0, "precision_miss_hyp": set()}
    if not path or not path.exists():
        return out
    txt = path.read_text(encoding="utf-8", errors="replace")
    for key, dst in (("miss_cov", "miss_cov_gt"), ("miss_init", "miss_init_gt"),
                     ("miss_ss", "miss_ss_gt"), ("precision_miss_hyp", "precision_miss_hyp")):
        m = re.search(TRACK_PAT[key], txt, flags=re.MULTILINE)
        if m:
            out[dst] = parse_semicolon_ints(m.group(1))
    m = re.search(TRACK_PAT["miss_ss_count"], txt, flags=re.MULTILINE)
    out["miss_ss_count"] = int(m.group(1)) if m else len(out["miss_ss_gt"])
    return out


def parse_swaps(path: Optional[Path], hypo_to_gt: Dict[int, Set[int]]) -> List[dict]:
    """Quoted-name blocks: '"name" frame hypo ...'. Returns [{frame, hypo_ids, gt_ids}]."""
    if not path or not path.exists():
        return []
    lines = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
             if not ln.lstrip().startswith("%")]
    text = "\n".join(lines)
    by_frame: Dict[int, Set[int]] = defaultdict(set)
    matches = list(FNAME_RE.finditer(text))
    if matches:
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            tokens = text[m.end():end].split()
            if len(tokens) >= 2 and safe_int(tokens[0]) is not None and safe_int(tokens[1]) is not None:
                by_frame[safe_int(tokens[0])].add(safe_int(tokens[1]))
    else:
        for ln in lines:
            ints = [safe_int(x) for x in re.findall(r"-?\d+", ln)]
            ints = [x for x in ints if x is not None]
            if len(ints) >= 2:
                by_frame[ints[0]].update(ints[1:])
    out = []
    for fr in sorted(by_frame):
        gts = set()
        for h in by_frame[fr]:
            gts.update(hypo_to_gt.get(h, set()))
        out.append({"frame": fr, "hypo_ids": sorted(by_frame[fr]), "gt_ids": sorted(gts)})
    return out


def parse_switchs(path: Optional[Path], hypo_to_gt: Dict[int, Set[int]]) -> Dict[int, List[dict]]:
    """Lines 'K: h1-->h2'. K is the frame. GT = common GT of h1 and h2 (else unique GT of one of them, else -1)."""
    out: Dict[int, List[dict]] = {}
    if not path or not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = SWITCH_LINE_RE.match(raw.strip())
        if not m:
            continue
        key, h1, h2 = int(m.group(1)), int(m.group(2)), int(m.group(3))
        g1 = hypo_to_gt.get(h1, set())
        g2 = hypo_to_gt.get(h2, set())
        common = sorted(g1 & g2)
        if common:
            gts = common
        elif len(g1) == 1 and not g2:
            gts = sorted(g1)
        elif len(g2) == 1 and not g1:
            gts = sorted(g2)
        else:
            gts = [-1]
        for g in gts:
            rec = {"gt": g, "h1": h1, "h2": h2}
            lst = out.setdefault(key, [])
            if rec not in lst:
                lst.append(rec)
    return out


def load_tracks(path: Path) -> Dict[int, List[Tuple[int, int, int, int, int]]]:
    tracks: Dict[int, List[Tuple[int, int, int, int, int]]] = defaultdict(list)
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            vals = [safe_int(x) for x in parts[:6]]
            if None in vals:
                continue
            fr, tid, x, y, w, h = vals
            tracks[fr].append((tid, x, y, w, h))
    return tracks


# ============================================================
# Rendering
# ============================================================
def put_text_box(frame, text: str, x: int, y: int, font_scale=0.62, thickness=2, pad=8,
                 text_bgr=(255, 255, 255), bg_bgr=(0, 0, 0)) -> int:
    if not text:
        return 0
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    h, w = frame.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2 = min(w - 1, x1 + tw + 2 * pad)
    y2 = min(h - 1, y1 + th + 2 * pad)
    cv2.rectangle(frame, (x1, y1), (x2, y2), bg_bgr, -1)
    cv2.putText(frame, text, (x1 + pad, y1 + pad + th), font, font_scale, text_bgr, thickness, cv2.LINE_AA)
    return (y2 - y1) + 6


def render_video(vid: str, video_path: Path, tracks_txt: Path, out_path: Path, swaps: List[dict],
                 switchs: Dict[int, List[dict]], misses: dict, assoc_gt_to_hypo: Dict[int, Set[int]],
                 draw_mode: str, cmap_name: str, frame_offset: int, max_logs: int, draw_logs: bool,
                 header: str):
    tracks = load_tracks(tracks_txt)
    alive = {tid for items in tracks.values() for tid, *_ in items}

    swap_frames: Dict[int, Set[int]] = defaultdict(set)
    swapped_hypo: Set[int] = set()
    for e in swaps:
        for h in e["hypo_ids"]:
            if h in alive:
                swap_frames[e["frame"]].add(h)
                swapped_hypo.add(h)
    switched_hypo: Set[int] = set()
    for evs in switchs.values():
        for e in evs:
            for h in (e["h1"], e["h2"]):
                if h in alive:
                    switched_hypo.add(h)

    def hyps_of(gts):
        s: Set[int] = set()
        for g in gts:
            s.update(h for h in assoc_gt_to_hypo.get(int(g), set()) if h in alive)
        return s

    miss_ss_hypo = hyps_of(misses["miss_ss_gt"])
    miss_cov_hypo = hyps_of(misses["miss_cov_gt"])
    miss_init_hypo = hyps_of(misses["miss_init_gt"])
    precision_hypo = {h for h in misses["precision_miss_hyp"] if h in alive}
    affected = swapped_hypo | switched_hypo | miss_ss_hypo | miss_cov_hypo | miss_init_hypo | precision_hypo

    def keep(tid: int) -> bool:
        if draw_mode == "all":
            return True
        if draw_mode == "affected_only":
            return tid in affected
        if draw_mode == "swapped_only":
            return tid in swapped_hypo
        if draw_mode == "switched_only":
            return tid in switched_hypo
        if draw_mode == "misses_only":
            return tid in (miss_ss_hypo | miss_cov_hypo | miss_init_hypo | precision_hypo)
        return True

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    C_MISS_SS, C_MISS_COV, C_MISS_INIT = (0, 0, 255), (0, 255, 255), (255, 255, 0)
    C_PM, C_SWAP, C_SWITCH = (0, 255, 0), (0, 165, 255), (255, 0, 255)

    swap_log: deque = deque(maxlen=max_logs)
    switch_log: deque = deque(maxlen=max_logs)
    counts_line = (f"misses MSS:{len(misses['miss_ss_gt'])} MC:{len(misses['miss_cov_gt'])} "
                   f"MI:{len(misses['miss_init_gt'])} PM:{len(precision_hypo)}")
    fixed_lines = [(counts_line, (255, 255, 255))]
    if precision_hypo:
        fixed_lines.append(("precision H: " + ",".join(str(h) for h in sorted(precision_hypo)), C_PM))

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        look = frame_idx + frame_offset
        swap_now = {h for h in swap_frames.get(look, set())}
        sw_events = switchs.get(look, [])
        switch_now: Set[int] = set()
        for e in sw_events:
            for h in (e["h1"], e["h2"]):
                if h in alive:
                    switch_now.add(h)

        for tid, x, y, w, h in tracks.get(look, []):
            if not keep(tid):
                continue
            color, thick, label = color_from_cmap(tid, cmap_name), 2, f"ID {tid}"
            if tid in miss_ss_hypo:
                color, thick, label = C_MISS_SS, 5, f"MSS {tid}"
            elif tid in miss_cov_hypo:
                color, thick, label = C_MISS_COV, 4, f"MC {tid}"
            elif tid in miss_init_hypo:
                color, thick, label = C_MISS_INIT, 4, f"MI {tid}"
            elif tid in precision_hypo:
                color, thick, label = C_PM, 5, f"PM {tid}"
            elif tid in swap_now:
                color, thick, label = C_SWAP, 5, f"SP {tid}"
            elif tid in switch_now:
                color, thick, label = C_SWITCH, 5, f"ST {tid}"
            elif tid in swapped_hypo:
                color, thick, label = C_SWAP, 3, f"SP {tid}"
            elif tid in switched_hypo:
                color, thick, label = C_SWITCH, 3, f"ST {tid}"
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, thick)
            cv2.putText(frame, label, (x, max(20, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

        if draw_logs:
            if swap_now:
                entry = f"f={look} swap H: " + ",".join(str(x) for x in sorted(swap_now))
                if not swap_log or swap_log[0] != entry:
                    swap_log.appendleft(entry)
            if sw_events:
                items = ", ".join(
                    f"GT({e['gt']}) H({e['h1']}->{e['h2']})" if e["gt"] >= 0 else f"H({e['h1']}->{e['h2']})"
                    for e in sw_events[:4])
                entry = f"f={look} switch: {items}"
                if not switch_log or switch_log[0] != entry:
                    switch_log.appendleft(entry)

        y = 10
        y += put_text_box(frame, header, 10, y)
        if draw_logs:
            for line, col in fixed_lines:
                y += put_text_box(frame, line, 10, y, text_bgr=col)
            for line in list(swap_log):
                y += put_text_box(frame, line, 10, y, text_bgr=C_SWAP)
            for line in list(switch_log):
                y += put_text_box(frame, line, 10, y, text_bgr=C_SWITCH)
        out.write(frame)
        frame_idx += 1
    cap.release()
    out.release()


def video_has_problem(draw_mode: str, swaps, switchs, misses) -> bool:
    has_swaps = bool(swaps)
    has_switchs = bool(switchs)
    has_misses = bool(misses["miss_cov_gt"] or misses["miss_init_gt"] or misses["miss_ss_gt"]
                      or misses["precision_miss_hyp"])
    if draw_mode == "swapped_only":
        return has_swaps
    if draw_mode == "switched_only":
        return has_switchs
    if draw_mode == "misses_only":
        return has_misses
    return has_swaps or has_switchs or has_misses


# ============================================================
# Main
# ============================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Draw tracker problems (swaps, switches, misses) on the videos.")
    ap.add_argument("--tracking_dir", required=True, type=Path)
    ap.add_argument("--eval_all", required=True, type=Path)
    ap.add_argument("--videos_dir", required=True, type=Path)
    ap.add_argument("--out_root", required=True, type=Path)
    ap.add_argument("--csv", type=Path, default=None, help="optional: only ids in the column 'id' (BOM-safe)")
    ap.add_argument("--video_ids", default=None, help="optional comma-separated ids")
    ap.add_argument("--draw_mode", default="affected_only",
                    choices=["all", "affected_only", "swapped_only", "switched_only", "misses_only"])
    ap.add_argument("--frame_offset", type=int, default=0)
    ap.add_argument("--cmap", default="tab20")
    ap.add_argument("--max_logs", type=int, default=8)
    ap.add_argument("--no_logs", action="store_true", help="draw boxes only, no text logs")
    ap.add_argument("--only_nonempty", action="store_true", help="write only videos with a problem in draw_mode")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    preds = scan_tracking(args.tracking_dir.resolve())
    eval_root = normalize_eval_root(args.eval_all)
    eidx = build_eval_index(eval_root)
    ids = set(preds)
    if args.csv:
        with open(args.csv, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows or "id" not in rows[0]:
            raise SystemExit(f"csv {args.csv} needs a column 'id'; found {list(rows[0].keys()) if rows else []}")
        ids &= {str(r["id"]).strip() for r in rows}
    if args.video_ids:
        ids &= {v.strip() for v in args.video_ids.split(",") if v.strip()}
    skipped_no_eval = sorted(i for i in ids if i not in eidx)
    ids = sorted(ids, key=lambda x: (len(x), x))
    if not ids:
        raise SystemExit("no ids: no prediction files (after filters)")

    out_root = args.out_root.resolve()
    vids_out = out_root / "videos"
    json_out = out_root / "json"
    vids_out.mkdir(parents=True, exist_ok=True)
    json_out.mkdir(parents=True, exist_ok=True)
    log(f"[INFO] predictions={len(preds)} eval ids={len(eidx)} processed={len(ids)} "
        f"no eval files={len(skipped_no_eval)}")

    report = {"rendered": [], "no_problem": [], "no_video": [], "no_eval": skipped_no_eval, "failed": {}}
    swaps_json, switchs_json, misses_json = {}, {}, {}
    for vid in ids:
        files = eidx.get(vid, {"assoc": None, "switchs": None, "swaps": None, "track": None})
        assoc = parse_list_associations(files["assoc"])
        swaps = parse_swaps(files["swaps"], assoc["hypo_to_gt"])
        switchs = parse_switchs(files["switchs"], assoc["hypo_to_gt"])
        misses = parse_track_txt(files["track"])
        if not video_has_problem(args.draw_mode, swaps, switchs, misses):
            report["no_problem"].append(vid)
            if args.only_nonempty:
                continue
        if swaps:
            swaps_json[vid] = swaps
        if switchs:
            switchs_json[vid] = {str(k): v for k, v in switchs.items()}
        if any(misses[k] for k in ("miss_cov_gt", "miss_init_gt", "miss_ss_gt", "precision_miss_hyp")):
            misses_json[vid] = {k: sorted(v) if isinstance(v, set) else v for k, v in misses.items()}

        video = find_video(args.videos_dir.resolve(), vid)
        if video is None:
            report["no_video"].append(vid)
            log(f"[SKIP] {vid}: no video {vid}{'/'.join(VIDEO_EXTS)} under {args.videos_dir}")
            continue
        out_path = vids_out / f"{vid}.mp4"
        if out_path.exists() and not args.overwrite:
            log(f"[SKIP] {vid}: exists {out_path} (use --overwrite)")
            continue
        header = (f"{args.draw_mode} | VID:{vid} | SP:{len(swaps)} ST:{sum(len(v) for v in switchs.values())} "
                  f"MC:{len(misses['miss_cov_gt'])} MI:{len(misses['miss_init_gt'])} "
                  f"MSS:{len(misses['miss_ss_gt'])} PM:{len(misses['precision_miss_hyp'])}")
        try:
            render_video(vid, video, preds[vid], out_path, swaps, switchs, misses, assoc["gt_to_hypo"],
                         args.draw_mode, args.cmap, args.frame_offset, args.max_logs, not args.no_logs, header)
            report["rendered"].append(vid)
            log(f"[OK]   {vid} -> {out_path.name}")
        except Exception as exc:  # keep going on one bad video
            report["failed"][vid] = str(exc)
            log(f"[FAIL] {vid}: {exc}")

    for name, data in (("swaps", swaps_json), ("switchs", switchs_json), ("misses", misses_json),
                       ("run", report)):
        (json_out / f"{name}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"Done. rendered={len(report['rendered'])} no_problem={len(report['no_problem'])} "
        f"no_video={len(report['no_video'])} failed={len(report['failed'])}")
    log(f"videos: {vids_out}\njson:   {json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
