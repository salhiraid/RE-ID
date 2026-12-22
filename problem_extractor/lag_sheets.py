"""Per-problem query x gallery sheets for the problems-only temporal evaluation (docs/FULL_EVAL.md 4b.2).

One JPEG per swap / switch problem that has at least one involved query crop: rows = up to `n_queries` crops of each involved
hypothesis at lags 1..max_lag, columns = every crop at frame T, cell = cosine of the two templates, with the label of the
pair (green positive / red negative / grey unknown), the own-hypothesis column, and the top-1 of the row.
`sheet_layout` decides what is shown (columns, parts, marks, ranks) and `sheet_geometry` where every rectangle and text goes (both
pure and tested, including a check that no two texts overlap); `draw_sheet` only paints the geometry.
A gallery of more than MAX_COLS crops is split into parts of at most MAX_COLS columns (same rows, header and legend).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import reid_problem  # noqa: F401  (puts the eval kit on sys.path)
from .event_check import t_text
from .annotations import AnnBoxes, load_annotations
from .inputs import find_video
from reid_eval.matches import BG, GREEN, GREY, INK, ORANGE, RED, _put, _Tiles  # noqa: E402

BLUE = (200, 110, 30)          # BGR of the low end of the cell scale and of the annotation boxes
SCOPES = ("all", "cross_track")
MIN_WIDTH = 1000
MAX_COLS = 16                  # columns per part
MIN_TILE, MAX_TILE = 80, 112
PAD, TXT_W, LINE = 6, 190, 15
FONT = cv2.FONT_HERSHEY_SIMPLEX

ORDER_TEXT = ("Columns of a gallery with more than %d crops are ordered: involved hypotheses first, then by the highest cosine over the rows "
              "(descending); marks (own, top1, a) and ranks are computed over the whole gallery." % MAX_COLS)


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def pick_queries(crops: Sequence, n: int) -> list:
    """Up to n crops evenly spaced over the frames; always the earliest and the one nearest to T (n >= 2); n = 1: the nearest."""
    cs = sorted(crops, key=lambda c: (c.frame, c.crop_uid))
    if len(cs) <= n:
        return cs
    if n <= 1:
        return cs[-1:]
    return [cs[i] for i in sorted(set(np.linspace(0, len(cs) - 1, n).round().astype(int)))]


def gt_text(identity: Optional[str]) -> str:
    return "-" if identity is None else str(identity)


def d_text(row: Optional[dict], scope: str) -> str:
    """d to the best positive: '-' without a positive, '?' when the distance is unknown."""
    if row is None or not row.get(f"has_positive_{scope}"):
        return "-"
    d = row.get(f"d_best_pos_{scope}")
    return "?" if d is None else f"{d:.1f}m"


def tile_for(n_cols: int) -> int:
    """Tile size: 112 px, shrinking with the columns of a part (at most MAX_COLS) down to MIN_TILE, never below."""
    n = max(1, min(n_cols, MAX_COLS))
    return int(np.clip((1800 - PAD - TXT_W - n * PAD) // (n + 1), MIN_TILE, MAX_TILE))


def sheet_layout(prob: dict, gallery: Sequence, hypo_crops: Dict[int, list], emb: dict, rows: Dict[Tuple[int, str], dict],
                 video: str, queries_mode: str, model: str, max_lag: int, n_queries: int = 6, note: str = "") -> dict:
    """Everything that is shown. gallery = every crop at T (any order); hypo_crops = crops of each involved hypothesis; rows = the
    per_problem_lag rows keyed by (T, query_crop_uid) (ranks and d come from them, so the sheet equals the csv).
    `gallery` (base order: hypothesis id, crop uid) and the cells of every row are in base order; `parts` give the display
    columns (base indices): up to MAX_COLS columns = base order in one part, more = split in parts of MAX_COLS (involved first,
    then by the highest cosine over the rows). Marks and best-positive columns are over the whole gallery."""
    T = int(prob["frame"])
    involved = [int(h) for h in dict.fromkeys(prob["hypo_ids"])]
    gal = sorted(gallery, key=lambda c: (c.hypo, c.crop_uid))                       # base order; ties of top-1: the first column
    G = np.stack([unit(emb[c.crop_uid]) for c in gal]) if gal else np.zeros((0, 1), np.float32)
    layout = {
        "header": [f"video {video}   problem {prob['problem_id']}   type {prob['type']}   {t_text(prob)}",
                   f"hypotheses (prediction ids) {prob['hypo_ids']}   problem GT ids {prob['gt_ids']}   queries: {queries_mode}   "
                   f"model: {model}   lags 1..{max_lag}, {n_queries} queries per hypothesis"],
        "note": note,
        "gallery": [{"crop": c, "label": f"h={c.hypo}  GT={gt_text(c.identity)}", "involved": c.hypo in involved} for c in gal],
        "blocks": [],
    }
    for h in involved:
        mine = [c for c in hypo_crops.get(h, []) if T - max_lag <= c.frame < T]
        block = {"hypo": h, "title": f"h={h} (prediction id)" + ("" if mine else f"   no crop at lags 1..{max_lag}"
                 + ("; it appears at T" if any(c.hypo == h for c in gal) else "")), "rows": []}
        for q in pick_queries(mine, n_queries):
            sims = G @ unit(emb[q.crop_uid]) if len(gal) else np.zeros(0, np.float32)
            own = np.array([c.hypo == q.hypo for c in gal], bool)
            kinds = ["unk" if q.identity is None or c.identity is None else "pos" if c.identity == q.identity else "neg" for c in gal]
            is_pos = np.array([k == "pos" for k in kinds], bool)
            first_max = lambda mask: int(np.argmax(np.where(mask, sims, -np.inf))) if mask.any() else None   # ties: the first column
            marks = {"top1_all": first_max(np.ones(len(gal), bool)), "top1_cross": first_max(~own),
                     "pos_all": first_max(is_pos), "pos_cross": first_max(is_pos & ~own)}
            row = rows.get((T, q.crop_uid))
            block["rows"].append({
                "crop": q, "lag": T - q.frame, "marks": marks,
                "label": f"h={q.hypo} GT={gt_text(q.identity)}", "label2": f"lag {T - q.frame} (frame {q.frame})",
                "rank": {sc: None if row is None or not row.get(f"has_positive_{sc}") else row[f"rank_best_pos_{sc}"] for sc in SCOPES},
                "d": {sc: d_text(row, sc) for sc in SCOPES},
                "cells": [{"cos": float(sims[j]), "kind": kinds[j], "own": bool(own[j]), "top1_all": j == marks["top1_all"],
                           "top1_cross": j == marks["top1_cross"], "bold_red": j == marks["top1_cross"] and kinds[j] == "neg"}
                          for j in range(len(gal))]})
        layout["blocks"].append(block)
    n = len(gal)
    if n <= MAX_COLS:
        order = list(range(n))
    else:
        best = np.full(n, -np.inf)
        for b in layout["blocks"]:
            for r in b["rows"]:
                best = np.maximum(best, [c["cos"] for c in r["cells"]])
        inv = [j for j in range(n) if layout["gallery"][j]["involved"]]
        order = inv + sorted((j for j in range(n) if j not in inv), key=lambda j: (-best[j], j))
    chunks = [order[i:i + MAX_COLS] for i in range(0, n, MAX_COLS)] or [[]]
    layout["order"] = order
    layout["parts"] = [{"index": i + 1, "n": len(chunks), "cols": c,
                        "text": f"part {i + 1}/{len(chunks)}, columns {i * MAX_COLS + 1}-{i * MAX_COLS + len(c)} of {n}"}
                       for i, c in enumerate(chunks)]
    layout["tile"] = tile_for(len(chunks[0]))
    layout["width"] = max(MIN_WIDTH, PAD + layout["tile"] + TXT_W + len(chunks[0]) * (layout["tile"] + PAD) + PAD)
    return layout


# ---------------------------------------------------------------- geometry (pure)

def text_item(text: str, x: int, y: int, scale: float, colour=INK, thick: int = 1, max_w: Optional[int] = None) -> dict:
    """A text with its pixel box; the scale shrinks (down to 0.28) and then the text is cut so that it fits max_w."""
    def size(t, s):
        (tw, th), bl = cv2.getTextSize(t, FONT, s, thick)
        return tw, th, bl
    if max_w is not None:
        while size(text, scale)[0] > max_w and scale > 0.28:
            scale = round(scale - 0.02, 2)
        while size(text, scale)[0] > max_w and len(text) > 1:
            text = text[:-1]
    tw, th, bl = size(text, scale)
    return {"text": text, "x": int(x), "y": int(y), "scale": scale, "colour": colour, "thick": thick, "box": (int(x), int(y) - th, int(x) + tw, int(y) + bl)}


def wrap(text: str, max_w: int, scale: float) -> List[str]:
    out, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if cur and cv2.getTextSize(t, FONT, scale, 1)[0][0] > max_w:
            out.append(cur)
            cur = w
        else:
            cur = t
    return out + ([cur] if cur else [])


def row_lines(lay: dict, r: dict, k: int) -> List[str]:
    """Text of a row header for part k (0-based): where the best positive / top-1 are when they are in another part."""
    lines = [r["label"], r["label2"], f"rank all {r['rank']['all'] or '-'} cross {r['rank']['cross_track'] or '-'}",
             f"d all {r['d']['all']}  cross {r['d']['cross_track']}"]
    if len(lay["parts"]) > 1:
        here = set(lay["parts"][k]["cols"])
        part_of = {c: p["index"] for p in lay["parts"] for c in p["cols"]}
        for what, keys in (("top1", (("top1_cross", "cross"), ("top1_all", "all"))), ("best pos", (("pos_cross", "cross"), ("pos_all", "all")))):
            other = [f"{scope} p{part_of[r['marks'][key]]}" for key, scope in keys
                     if r["marks"][key] is not None and r["marks"][key] not in here]
            if other:
                lines.append(f"{what} in " + ", ".join(other))
    return lines


MIN_LABEL_BOX = 14
PANEL_NOTE = ("Context panel: the label of a box narrower than %d px (as drawn) and a label that would overlap another label is not drawn "
              "(involved hypotheses first, then the annotation boxes, then the other predictions)." % MIN_LABEL_BOX)


LEGEND = ["Cell colour = cosine of the two templates: blue (<= 0), white (0.5), orange (>= 1).",
          "Border: green = positive (same GT id), red = negative, grey = a GT id is missing. Dotted inner border + 'own' = the query's own "
          "hypothesis (removed in cross_track).",
          "Thick border + 'top1' = best cosine of the row without the own column (cross_track); bold red number = that top-1 is a negative; "
          "small 'a' = top-1 of scope all.",
          "Orange frame + INV on a column = hypothesis involved in the problem. Row text: rank of the best positive (1 = top-1) for scope all and "
          "cross_track, d = metres to it ('?' unknown, '-' no positive).",
          PANEL_NOTE]


def sheet_geometry(lay: dict, k: int, ctx_h: int = 0) -> dict:
    """Pixel positions of part k (0-based): texts (with boxes), column tiles, row thumbnails and cells, canvas size. `ctx_h` = height
    reserved for the context panel."""
    tile, W = lay["tile"], lay["width"]
    part = lay["parts"][k]
    cols = part["cols"]
    x0 = PAD + tile + TXT_W
    texts: List[dict] = []
    add = lambda *a, **kw: texts.append(text_item(*a, **kw)) or texts[-1]
    header = [(t, INK) for t in lay["header"]] + ([(lay["note"], RED)] if lay["note"] else [])
    if len(lay["parts"]) > 1:
        header += [(part["text"], INK), (ORDER_TEXT, INK)]
    y = 4
    for t, colour in header:
        for line in wrap(t, W - 2 * PAD, 0.45):
            y += 16
            add(line, PAD, y, 0.45, colour)
    y += 8
    ctx_y = y
    y += ctx_h
    col_tiles = []
    for pos, j in enumerate(cols):
        g, x = lay["gallery"][j], x0 + pos * (tile + PAD)
        col_tiles.append({"x": x, "y": y, "gallery": g})
        c = g["crop"]
        add(f"h={c.hypo}", x, y + tile + 14, 0.4, INK, max_w=tile + PAD - 2)
        add(f"GT={gt_text(c.identity)}", x, y + tile + 28, 0.4, INK, max_w=tile + PAD - 2)
        if g["involved"]:
            add("INV", x, y + tile + 42, 0.4, (0, 90, 220))
    y += tile + 50
    n_lines = max([len(row_lines(lay, r, k)) for b in lay["blocks"] for r in b["rows"]] or [4])
    row_h = max(tile + 6, LINE * n_lines + 8)
    rows, cells = [], []
    for b in lay["blocks"]:
        y += 14
        add(b["title"], PAD, y, 0.5, INK, max_w=W - 2 * PAD)
        y += 6
        for r in b["rows"]:
            rows.append({"x": PAD, "y": y, "row": r})
            for i, line in enumerate(row_lines(lay, r, k)):
                add(line, PAD + tile + 6, y + 13 + i * LINE, 0.42 if i == 0 else 0.38, INK, max_w=TXT_W - 8)
            for pos, j in enumerate(cols):
                c, x = r["cells"][j], x0 + pos * (tile + PAD)
                cells.append({"x": x, "y": y, "cell": c})
                s = tile / 112
                num = text_item(f"{c['cos']:.2f}", 0, 0, 0.7 * s, RED if c["bold_red"] else INK, 2 if c["bold_red"] else 1, max_w=tile - 14)
                tw, th = num["box"][2] - num["box"][0], num["box"][3] - num["box"][1]
                add(num["text"], x + (tile - tw) // 2, y + tile // 2 + th // 2, num["scale"], num["colour"], num["thick"])
                tag = max(0.34, 0.45 * s)
                if c["top1_cross"]:
                    add("top1", x + 8, y + 18, tag, INK)
                if c["top1_all"]:
                    tw_a = cv2.getTextSize("a", FONT, tag, 1)[0][0]
                    add("a", x + tile - 8 - tw_a, y + 18, tag, INK)
                if c["own"]:
                    add("own", x + 8, y + tile - 10, tag, INK)
            y += row_h
    y += 10
    for t in LEGEND + ([ORDER_TEXT] if len(lay["parts"]) > 1 else []):
        for line in wrap(t, W - 2 * PAD, 0.38):
            y += LINE
            add(line, PAD, y, 0.38, INK)
    return {"W": W, "H": y + 10, "tile": tile, "x0": x0, "ctx_y": ctx_y, "texts": texts, "col_tiles": col_tiles, "rows": rows,
            "cells": cells, "row_h": row_h}


def boxes_overlap(a: tuple, b: tuple) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


# ---------------------------------------------------------------- painting

def cell_colour(cos: float) -> Tuple[int, int, int]:
    """Diverging scale in BGR: blue at cos <= 0, white at 0.5, orange at cos >= 1."""
    t = float(np.clip(cos, 0.0, 1.0))
    lo, mid, hi = np.array(BLUE, float), np.array((255, 255, 255), float), np.array(ORANGE, float)
    c = lo + (mid - lo) * (t / 0.5) if t < 0.5 else mid + (hi - mid) * ((t - 0.5) / 0.5)
    return tuple(int(x) for x in c)


def dotted_rect(img, p0, p1, colour, step=6, thick=1):
    (x0, y0), (x1, y1) = p0, p1
    for x in range(x0, x1, step * 2):
        cv2.line(img, (x, y0), (min(x + step, x1), y0), colour, thick)
        cv2.line(img, (x, y1), (min(x + step, x1), y1), colour, thick)
    for y in range(y0, y1, step * 2):
        cv2.line(img, (x0, y), (x0, min(y + step, y1)), colour, thick)
        cv2.line(img, (x1, y), (x1, min(y + step, y1)), colour, thick)


def dashed_box(img, box, colour, thick=2, dash=8):
    x, y, w, h = (int(round(v)) for v in box)
    dotted_rect(img, (x, y), (x + w, y + h), colour, step=dash, thick=thick)


def label(img, text, org, colour, scale=0.5, placed: Optional[list] = None, alternatives: Sequence = ()) -> bool:
    """Text on a white background so it stays readable on the video frame; clamped to stay inside the image. With `placed` (a list of
    rectangles of the labels already drawn) the label is moved to the first of org + alternatives that overlaps none of them, and is not
    drawn (False) when every position overlaps."""
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    for o in (org, *alternatives):
        x = int(np.clip(o[0], 1, max(1, img.shape[1] - tw - 2)))
        y = int(np.clip(o[1], th + 2, max(th + 2, img.shape[0] - 4)))
        rect = (x - 1, y - th - 2, x + tw + 1, y + 3)
        if placed is None or not any(boxes_overlap(rect, r) for r in placed):
            break
    else:
        return False
    cv2.rectangle(img, rect[:2], rect[2:], (255, 255, 255), -1)
    _put(img, text, (x, y), scale, colour, 1)
    if placed is not None:
        placed.append(rect)
    return True



def context_panel(frame: np.ndarray, gallery: Sequence, involved: Sequence[int], anns: AnnBoxes, T: int, width: int) -> np.ndarray:
    """Frame T (downscaled to `width` at most) with the predicted boxes (solid, h<hypo>; involved hypotheses in orange, thick) and the
    annotation boxes of frame T (dashed blue, GT<id>; the label goes above the box when it would leave the panel at the bottom)."""
    s = min(1.0, width / frame.shape[1])
    img = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame.copy()
    for aid, (x, y, w, h) in anns.get(T, []):
        dashed_box(img, (x * s, y * s, w * s, h * s), BLUE)
    for c in gallery:
        x, y, w, h = c.bbox
        inv = c.hypo in involved
        cv2.rectangle(img, (int(x * s), int(y * s)), (int((x + w) * s), int((y + h) * s)), ORANGE if inv else (90, 90, 90), 3 if inv else 1)
    placed: list = []
    todo = [(0, c.bbox, f"h{c.hypo}", (0, 90, 220), 0.5, False) for c in gallery if c.hypo in involved]
    todo += [(1, (x, y, w, h), f"GT{aid}", BLUE, 0.45, True) for aid, (x, y, w, h) in anns.get(T, [])]
    todo += [(2, c.bbox, f"h{c.hypo}", INK, 0.5, False) for c in gallery if c.hypo not in involved]
    for _, (x, y, w, h), text, colour, scale, below_first in sorted(todo, key=lambda t: t[0]):
        if w * s < MIN_LABEL_BOX:
            continue
        top, bottom = (x * s + 2, y * s - 4), (x * s + 2, (y + h) * s + 14)
        if below_first and bottom[1] > img.shape[0] - 4:
            below_first = False
        a, b = (bottom, top) if below_first else (top, bottom)
        label(img, text, a, colour, scale, placed, (b, (a[0], a[1] + (14 if a is top else -14)), (a[0] + 24, a[1])))
    return img


def draw_sheet(lay: dict, k: int, tiles: _Tiles, context: Optional[np.ndarray] = None) -> np.ndarray:
    """Paint part k (0-based) of a layout."""
    ctx_h = (context.shape[0] + PAD) if context is not None else 0
    g = sheet_geometry(lay, k, ctx_h)
    tile = g["tile"]
    canvas = np.full((g["H"], g["W"], 3), BG, np.uint8)
    if context is not None:
        cw = min(context.shape[1], g["W"] - PAD)
        canvas[g["ctx_y"]:g["ctx_y"] + context.shape[0], PAD:PAD + cw] = context[:, :cw]
    for ct in g["col_tiles"]:
        x, y, gl = ct["x"], ct["y"], ct["gallery"]
        canvas[y:y + tile, x:x + tile] = tiles.get(gl["crop"])
        cv2.rectangle(canvas, (x - 1, y - 1), (x + tile, y + tile), ORANGE if gl["involved"] else GREY, 3 if gl["involved"] else 1)
    for r in g["rows"]:
        canvas[r["y"]:r["y"] + tile, r["x"]:r["x"] + tile] = tiles.get(r["row"]["crop"])
        cv2.rectangle(canvas, (r["x"] - 1, r["y"] - 1), (r["x"] + tile, r["y"] + tile), INK, 1)
    for ce in g["cells"]:
        x, y, c = ce["x"], ce["y"], ce["cell"]
        cv2.rectangle(canvas, (x, y), (x + tile - 1, y + tile - 1), cell_colour(c["cos"]), -1)
        colour = {"pos": GREEN, "neg": RED, "unk": GREY}[c["kind"]]
        cv2.rectangle(canvas, (x, y), (x + tile - 1, y + tile - 1), colour, 7 if c["top1_cross"] else 2)
        if c["own"]:
            dotted_rect(canvas, (x + 6, y + 6), (x + tile - 7, y + tile - 7), INK)
    for t in g["texts"]:
        _put(canvas, t["text"], (t["x"], t["y"]), t["scale"], t["colour"], t["thick"])
    return canvas


def read_frames(video: Path, wanted: Sequence[int]) -> Dict[int, np.ndarray]:
    """Frames by index, decoded once in order (the frame index rule of track_dataset: the n-th decoded frame is frame n)."""
    cap = cv2.VideoCapture(str(video))
    out: Dict[int, np.ndarray] = {}
    try:
        if not cap.isOpened():
            return out
        idx = 0
        for T in sorted(set(wanted)):
            while idx < T:
                if not cap.grab():
                    return out
                idx += 1
            ok, img = cap.read()
            idx += 1
            if not ok:
                break
            out[T] = img
    finally:
        cap.release()
    return out


def context_source(videos_dir: Optional[Path], annotation_dir: Optional[Path], vid: str, vindex: Optional[dict]):
    """(video file or None, annotations or None, note): the note says why there is no context panel ('' = available)."""
    if videos_dir is None or annotation_dir is None:
        return None, None, "context panel: not requested (give --videos-dir and --annotation-dir)"
    video = find_video(vindex, vid) if vindex is not None else None
    if video is None:
        return None, None, f"context panel skipped: no video file for {vid} in {videos_dir}"
    anns = load_annotations(Path(annotation_dir) / f"{vid}.xml")
    if anns is None:
        return None, None, f"context panel skipped: no annotation file {Path(annotation_dir) / (vid + '.xml')}"
    return video, anns, ""


def part_name(problem_id: str, k: int) -> str:
    return f"{problem_id}.jpg" if k == 0 else f"{problem_id}_p{k + 1}.jpg"


def write_video_sheets(out: Path, vid: str, probs: Sequence[dict], crops: dict, emb: dict, rows: Sequence[dict], *, max_lag: int,
                       queries_mode: str, model: str, n_queries: int = 6, videos_dir: Optional[Path] = None,
                       annotation_dir: Optional[Path] = None, vindex: Optional[dict] = None, budget: Optional[int] = None) -> dict:
    """Write sheets/<vid>/<problem_id>[_pK].jpg and index.md for the problems of one video (probs = swap / switch problems with a
    frame). Returns {"n": problems written, "dropped": problems not written because of the budget (most sheets still allowed;
    None = no cap), "note": context note, "entries": index rows}."""
    by_frame: Dict[int, list] = {}
    by_hypo: Dict[int, list] = {}
    for c in crops.values():
        by_frame.setdefault(c.frame, []).append(c)
        by_hypo.setdefault(c.hypo, []).append(c)
    keyed = {(r["T"], r["query_crop_uid"]): r for r in rows}
    video, anns, note = context_source(videos_dir, annotation_dir, vid, vindex)
    todo = []
    for p in probs:
        T, inv = int(p["frame"]), {int(h) for h in p["hypo_ids"]}
        # the involved queries of this problem: rows of its own (problem ids of a shared T are joined by ';'), each crop once
        mine = {r["query_crop_uid"]: r for r in rows
                if r["T"] == T and r["hypo_id"] in inv and str(p["problem_id"]) in str(r["problem_id"]).split(";")}
        if mine and T in by_frame:
            todo.append((p, list(mine.values())))
    dropped = 0
    if budget is not None and len(todo) > max(budget, 0):
        dropped = len(todo) - max(budget, 0)
        todo = todo[:max(budget, 0)]
    frames = read_frames(video, [int(p["frame"]) for p, _ in todo]) if video is not None and todo else {}
    d = Path(out) / "sheets" / vid
    entries = []
    for p, mine in todo:
        T = int(p["frame"])
        ctx_note = note or ("" if T in frames else f"context panel skipped: frame {T} of {video} could not be decoded")
        gal = by_frame[T]
        lay = sheet_layout(p, gal, {h: by_hypo.get(h, []) for h in {int(h) for h in p["hypo_ids"]}}, emb, keyed, vid, queries_mode, model,
                           max_lag, n_queries, ctx_note)
        ctx = None if ctx_note else context_panel(frames[T], gal, [int(h) for h in p["hypo_ids"]], anns, T, lay["width"] - 2 * PAD)
        tiles = _Tiles(lay["tile"])
        d.mkdir(parents=True, exist_ok=True)
        for k in range(len(lay["parts"])):
            if not cv2.imwrite(str(d / part_name(p["problem_id"], k)), draw_sheet(lay, k, tiles, ctx), [cv2.IMWRITE_JPEG_QUALITY, 90]):
                raise RuntimeError(f"cannot write the sheet of {p['problem_id']}")
        rank = lambda sc: min((r[f"rank_best_pos_{sc}"] for r in mine if r[f"rank_best_pos_{sc}"] is not None), default=None)
        entries.append({"problem_id": p["problem_id"], "type": p["type"], "T": T, "hypo_ids": list(p["hypo_ids"]),
                        "gt_ids": list(p["gt_ids"]), "n_queries": len(mine), "rank_all": rank("all"), "rank_cross_track": rank("cross_track"),
                        "n_gallery": len(gal), "n_parts": len(lay["parts"]), "note": ctx_note})
    if entries or dropped:
        dash = lambda x: "-" if x is None else x
        parts = lambda e: "-" if e["n_parts"] == 1 else ", ".join(f"[p{k + 1}]({part_name(e['problem_id'], k)})" for k in range(1, e["n_parts"]))
        md = [f"# Lag sheets: video {vid}", "", f"Queries: {queries_mode}; model {model}. Rank = the best rank of the best positive over the "
              "involved queries (lags 1..%d); `-` = no positive in the gallery of that scope. A gallery of more than %d crops is split in "
              "parts (`<problem>_p2.jpg`, ...): %s" % (max_lag, MAX_COLS, ORDER_TEXT), ""]
        if note:
            md += [f"Note: {note}", ""]
        if dropped:
            md += [f"Note: {dropped} more sheet(s) of this video were not written (--max-sheets).", ""]
        md += ["| problem | type | T | hypotheses | GT ids | queries | gallery | rank all | rank cross_track | other parts |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        md += [f"| [{e['problem_id']}]({e['problem_id']}.jpg) | {e['type']} | {e['T']} | {e['hypo_ids']} | {e['gt_ids']} | {e['n_queries']} "
               f"| {e['n_gallery']} | {dash(e['rank_all'])} | {dash(e['rank_cross_track'])} | {parts(e)} |" for e in entries]
        (d / "index.md").parent.mkdir(parents=True, exist_ok=True)
        (d / "index.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"n": len(entries), "dropped": dropped, "note": note, "entries": entries}
