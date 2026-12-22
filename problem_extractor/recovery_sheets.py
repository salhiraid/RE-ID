"""Sheets of the recovery evaluation (docs/FULL_EVAL.md 4c, 4d): post-event query crops (rows) against the sampled history tracks (columns); with
direction `history_query` the rows are the history tracks of the involved hypotheses (their last crop, text with the sampled frames) and the columns
the post-event tracks (thumbnails of the first crop of each third of their crops). Keypoint overlap (`kp shared/union (rate)`) in every cell and `nvis`
under every thumbnail when the rows carry it.

Same look and rules as the lag sheets (lag_sheets.py, 4b.2): `sheet_layout` decides what is shown (columns, parts, marks, status text),
`sheet_geometry` where it goes (real text sizes; a test checks that no two texts overlap), `draw_sheet` only paints it. The column
header of a history track is a vertical strip with one thumbnail per part (start / mid / end).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from .lag_sheets import (BLUE, LINE, MAX_COLS, MIN_WIDTH, PAD, TXT_W, boxes_overlap, cell_colour, context_panel, context_source,  # noqa: F401
                         dotted_rect, gt_text, part_name, pick_queries, read_frames, text_item, tile_for, wrap)
from .event_check import t_text
from .lag_sheets import PANEL_NOTE
from reid_eval.matches import BG, GREEN, GREY, INK, ORANGE, RED, _put, _Tiles  # noqa: E402

ORDER_TEXT = ("Columns of a gallery with more than %d tracks are ordered: involved hypotheses first, then by the highest headline score over "
              "the rows (descending); marks (own, top1) and ranks are computed over the whole gallery." % MAX_COLS)
GOOD = (60, 150, 40)
KP_TILE = 96                                    # smallest tile when the cells carry the kp line (it needs a line of its own below the score)


def part_letters(n_parts: int, i: int) -> str:
    """Letters of the variants that use part i of a track with n_parts parts (start = 0, mid = n // 2, end = n - 1)."""
    s = "".join(l for l, p in (("s", 0), ("m", n_parts // 2), ("e", n_parts - 1)) if p == i)
    return s or str(i + 1)


def short(v: float) -> str:
    t = f"{v:.2f}"
    return t.replace("0.", ".", 1) if t.startswith(("0.", "-0.")) else t


def track_info(t, direction: str = "post_query") -> List[str]:
    """Column header lines of a track: window crops and sampled crops, window crops per part, first and last frame of the window history
    (history_query: the post-event crops of the candidate, split in thirds s m e)."""
    n = len(t.parts)
    first = f"n={len(t.crops)} post crops" if direction == "history_query" else f"n={len(t.crops)} sampled {sum(len(p) for p in t.parts)}"
    return [first, " ".join(f"{part_letters(n, i)}{k}" for i, k in enumerate(t.part_sizes)), f"f{t.first_frame}-f{t.last_frame}"]


def kp_text(kp: Optional[tuple]) -> str:
    """`kp 9/14 (64%)`: mean shared / mean union visible keypoints (rounded) and the pooled rate; `kp n/a` without keypoint information."""
    return "kp n/a" if kp is None else f"kp {round(kp[0])}/{round(kp[1])} ({round(100 * kp[2])}%)"


def sheet_layout(prob: dict, tracks: Sequence, blocks: Sequence[dict], video: str, model: str, params: dict, note: str = "") -> dict:
    """tracks: gallery tracks in base order (hypothesis id) with .hypo, .identity, .purity, .parts (sampled crops per part);
    blocks: [{"hypo", "title", "rows": [row]}] where a row is {"crop", "offset", "gt", "status", "scored", "why", "top1", "top1_correct",
    "rank", "verdict", "scores": {variant: array}, "correct": array, "own": index or None} and, with the distance factor, "d_px": array, "gap": array (frames),
    "fused_top1": index, "fused_correct": bool, "fused_verdict". Cells and marks are over the whole gallery."""
    involved = {int(h) for h in prob["hypo_ids"]}
    n = len(tracks)
    direction = params.get("direction", "post_query")
    has_kp = any(r.get("kp") is not None and not np.isnan(r["kp"]["rate"]).all() for b in blocks for r in b["rows"])    # no keypoints at all: nothing is drawn
    lay = {
        "direction": direction, "kp": has_kp,
        "header": [f"video {video}   problem {prob['problem_id']}   type {prob['type']}   {t_text(prob)}",
                   f"hypotheses (prediction ids) {prob['hypo_ids']}   problem GT ids {prob['gt_ids']}   model: {model}",
                   (f"queries: history tracks of {params['queries']} hypotheses (T-{params['window']}..T-1, {params['parts']} parts x {params['per_part']} sampled "
                    f"crops, s m e = start, mid, end part); gallery: post-event tracks, all their crops of frames T+{params['offset']}.."
                    f"T+{params['offset'] + params['post'] - 1} (s m e = first, middle, last third of the crops)" if direction == "history_query" else
                    f"queries: post-event crops of {params['queries']} hypotheses, frames T+{params['offset']}..T+{params['offset'] + params['post'] - 1}; "
                    f"gallery: history tracks of T-{params['window']}..T-1, {params['parts']} parts x {params['per_part']} sampled crops "
                    f"(s m e = start, mid, end part)")],
        "note": note, "max_parts": max([len(t.parts) for t in tracks] or [1]),
        "gallery": [{"track": t, "label": f"h={t.hypo}", "label2": f"GT={gt_text(t.identity)} ({round(100 * t.purity)}%)", "info": track_info(t, direction),
                     "involved": t.hypo in involved, "mixed": bool(t.mixed)} for t in tracks],
        "blocks": [],
    }
    for b in blocks:
        out = {"hypo": b["hypo"], "title": b["title"], "rows": []}
        for r in b["rows"]:
            sc, corr = r["scores"], r["correct"]
            kinds = ["unk" if r["gt"] is None or t.identity is None else "pos" if corr[j] else "neg" for j, t in enumerate(tracks)]
            best_correct = int(np.argmax(np.where(corr, sc["mean"], -np.inf))) if corr.any() else None
            marks = {"top1": r["top1"], "first_correct": best_correct}
            cells = [{"score": float(sc["mean"][j]), "parts": tuple(float(sc[v][j]) for v in ("start", "mid", "end")), "kind": kinds[j],
                      "own": r["own"] == j, "top1": r["top1"] == j, "bold_red": r["top1"] == j and kinds[j] == "neg",
                      "d_px": None if r.get("d_px") is None else float(r["d_px"][j]), "gap": None if r.get("gap") is None else int(r["gap"][j]),
                      "fused_top1": r.get("fused_top1") == j,
                      "kp": None if r.get("kp") is None or np.isnan(r["kp"]["rate"][j]) else
                      (float(r["kp"]["shared"][j]), float(r["kp"]["union"][j]), float(r["kp"]["rate"][j]))} for j in range(n)]
            out["rows"].append({**r, "marks": marks, "cells": cells})
        lay["blocks"].append(out)
    if n <= MAX_COLS:
        order = list(range(n))
    else:
        best = np.full(n, -np.inf)
        for b in lay["blocks"]:
            for r in b["rows"]:
                best = np.maximum(best, [c["score"] for c in r["cells"]])
        inv = [j for j in range(n) if lay["gallery"][j]["involved"]]
        order = inv + sorted((j for j in range(n) if j not in inv), key=lambda j: (-best[j], j))
    chunks = [order[i:i + MAX_COLS] for i in range(0, n, MAX_COLS)] or [[]]
    lay["order"] = order
    lay["parts"] = [{"index": i + 1, "n": len(chunks), "cols": c,
                     "text": f"part {i + 1}/{len(chunks)}, columns {i * MAX_COLS + 1}-{i * MAX_COLS + len(c)} of {n}"} for i, c in enumerate(chunks)]
    lay["tile"] = max(tile_for(len(chunks[0])), KP_TILE if has_kp else 0)
    lay["thumb"] = max(40, int(lay["tile"] * 0.55))
    lay["width"] = max(MIN_WIDTH, PAD + lay["tile"] + TXT_W + len(chunks[0]) * (lay["tile"] + PAD) + PAD)
    return lay


def row_lines(lay: dict, r: dict, k: int) -> List[str]:
    gt = gt_text(r["gt"])
    lines = list(r["head"]) if r.get("head") else [f"h={r['crop'].hypo} GT={gt}", f"frame {r['crop'].frame} (offset +{r['offset']})"]
    if r["scored"]:
        lines += [f"tracker: {r['status'].replace('_', ' ')}", f"re-ID top-1: {'correct' if r['top1_correct'] else 'wrong'}",
                  f"verdict: {r['verdict']}", f"rank 1st correct: {r['rank'] or '-'}"]
        if r.get("fused_verdict") is not None:
            lines += [f"fused: {'correct' if r['fused_correct'] else 'wrong'} -> {r['fused_verdict']}"]
    else:
        lines += [f"tracker: {r['status'].replace('_', ' ')}", f"not scored: {r['why']}"]
    if r.get("n_vis_text"):
        lines.append(r["n_vis_text"])
    if len(lay["parts"]) > 1:
        here = set(lay["parts"][k]["cols"])
        part_of = {c: p["index"] for p in lay["parts"] for c in p["cols"]}
        other = [f"{name} p{part_of[r['marks'][key]]}" for key, name in (("top1", "top1 in"), ("first_correct", "1st correct in"))
                 if r["marks"][key] is not None and r["marks"][key] not in here]
        lines += wrap(", ".join(other), TXT_W - 8, 0.38)
    return lines


THUMB_GAP = 26     # vertical space of one strip slot below its thumbnail: two lines, `GT=<GT of the crop>` and `<part letters> f<frame>`
THUMB_GAP_KP = 37  # with keypoints a third line: `nvis <n>`
INFO_LINE = 13     # line distance of the column header texts below the strip
LEGEND = ["Rows: post-event crops of the involved hypotheses (tracker status = the crop's own hypothesis in the history gallery: own correct / own wrong / "
          "own absent); verdict CORRECTED = re-ID top-1 is right where the tracker was wrong or absent, HARMED = re-ID top-1 is wrong where the tracker was right.",
          "Column header: vertical strip with the first sampled crop of each part (under it: GT=<GT of that crop> and the part letters s m e = start, mid, end "
          "with the frame f<n> of the crop), h=<hypothesis>, GT=<track identity over ALL crops of the history window> (purity of the labelled window crops), "
          "n=<window crops> sampled <sampled crops>, <part letter><window crops of that part>, f<first>-f<last> = first and last frame of the window history, "
          "INV = involved, `mixed` = purity < 60% (ties are mixed). "
          "Cell: headline score (mean over the sampled crops) and the scores of the start / mid / end part (s m e), colour blue (<= 0), white (0.5), orange (>= 1).",
          "Cell text `d=<px>px` = pixel distance between the query box centre and the centre of the box of the track's last history crop and `gap <k>f` = "
          "frames between the query and that crop (the distance factor); mark `f` = the best fused score of the row (cosine - lambda* d_px / scale), `fused: correct|wrong -> CORRECTED|HARMED|same` in the row text "
          "is its verdict.",
          "Border: green = correct track (identity equals the query GT), red = wrong, grey = a GT is missing. Dotted inner border + 'own' = the tracker's "
          "assignment. Thick border + 'top1' = best headline score of the row; bold red number = that top-1 is wrong.",
          PANEL_NOTE]
LEGEND_KP = ("Keypoints (diagnostic, not part of the score): `kp <shared>/<union> (<rate>%)` in a cell = visible keypoints shared by the crops of the row and "
             "of the column over those visible in either, rounded means over the crop pairs, rate = total shared / total union (`kp n/a` = no keypoint "
             "information); `nvis <n>` under a thumbnail = visible keypoints of that crop; `n_vis` in the row text = of the row's crop(s).")
LEGEND_HISTORY = ["Rows: the history track of each involved hypothesis (the thumbnail is its last crop before T; text: GT over the window with purity, history frames, "
                  "the sampled crops s m e and their keypoints); tracker status = the same hypothesis among the post-event tracks (own correct / own wrong / "
                  "own absent = no crop after T); verdict CORRECTED = re-ID top-1 is right where the tracker was wrong or absent, HARMED = re-ID top-1 is "
                  "wrong where the tracker was right.",
                  "Column header: vertical strip with the first crop of the first, middle and last third of the post-event crops (under it: GT=<GT of that crop>, "
                  "the letters s m e with its frame f<n>), h=<hypothesis>, GT=<identity over ALL post-event crops of the track> (purity), n=<post crops>, "
                  "<letter><crops of that third>, f<first>-f<last> = first and last post-event frame, INV = involved, `mixed` = purity < 60% (ties are mixed). "
                  "Cell: headline score = mean cosine over (sampled query crops x candidate crops) and the same for only the start / mid / end part of the query "
                  "(s m e), colour blue (<= 0), white (0.5), orange (>= 1).",
                  "Cell text `d=<px>px` = pixel distance between the centre of the query's last history box and the centre of the candidate's FIRST post-event box "
                  "and `gap <k>f` = frames between them; mark `f` = the best fused score of the row (cosine - lambda* d_px / scale), `fused: correct|wrong -> "
                  "CORRECTED|HARMED|same` in the row text is its verdict.",
                  LEGEND[3], PANEL_NOTE]


def legend_of(lay: dict) -> List[str]:
    return (LEGEND_HISTORY if lay["direction"] == "history_query" else LEGEND) + ([LEGEND_KP] if lay["kp"] else [])


def sheet_geometry(lay: dict, k: int, ctx_h: int = 0) -> dict:
    tile, W, th = lay["tile"], lay["width"], lay["thumb"]
    part, cols = lay["parts"][k], lay["parts"][k]["cols"]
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
    slot = th + (THUMB_GAP_KP if lay["kp"] else THUMB_GAP)
    col_tiles, strip_h = [], lay["max_parts"] * slot
    for pos, j in enumerate(cols):
        g, x = lay["gallery"][j], x0 + pos * (tile + PAD)
        col_tiles.append({"x": x, "y": y, "gallery": g, "thumbs": [(x, y + i * slot) for i in range(len(g["track"].parts))]})
        for i, part in enumerate(g["track"].parts):
            add(f"GT={gt_text(part[0].identity)}", x, y + i * slot + th + 11, 0.3, INK, max_w=tile - 4)
            add(f"{part_letters(len(g['track'].parts), i)} f{part[0].frame}", x, y + i * slot + th + 22, 0.3, INK, max_w=tile - 4)
            if lay["kp"]:
                add(f"nvis {'-' if part[0].n_visible is None else part[0].n_visible}", x, y + i * slot + th + 33, 0.3, INK, max_w=tile - 4)
        add(g["label"], x, y + strip_h + 12, 0.4, INK, max_w=tile + PAD - 2)
        add(g["label2"], x, y + strip_h + 12 + INFO_LINE, 0.4, INK, max_w=tile + PAD - 2)
        for n, line in enumerate(g["info"]):
            add(line, x, y + strip_h + 12 + INFO_LINE * (n + 2), 0.34, INK, max_w=tile + PAD - 2)
        yt = y + strip_h + 12 + INFO_LINE * 5
        if g["involved"]:
            add("INV", x, yt, 0.4, (0, 90, 220))
        if g["mixed"]:
            add("mixed", x + (34 if g["involved"] else 0), yt, 0.4, (0, 0, 200))
    y += strip_h + 12 + INFO_LINE * 5 + 8                                           # h=, GT=, three info lines, INV / mixed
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
                colour = {"CORRECTED": GOOD, "HARMED": RED}.get(line.split(" ")[-1] if line.startswith(("verdict", "fused")) else "", INK)
                add(line, PAD + tile + 6, y + 13 + i * LINE, 0.42 if i == 0 else 0.38, colour, max_w=TXT_W - 8)
            for pos, j in enumerate(cols):
                c, x = r["cells"][j], x0 + pos * (tile + PAD)
                cells.append({"x": x, "y": y, "cell": c})
                s = tile / 112
                num = text_item(f"{c['score']:.2f}", 0, 0, 0.7 * s, RED if c["bold_red"] else INK, 2 if c["bold_red"] else 1, max_w=tile - 14)
                tw, nh = num["box"][2] - num["box"][0], num["box"][3] - num["box"][1]
                add(num["text"], x + (tile - tw) // 2, y + int(tile * 0.4) + nh // 2 - 2, num["scale"], num["colour"], num["thick"])
                tag = max(0.34, 0.45 * s)
                if c["top1"]:
                    add("top1", x + 8, y + 18, tag, INK)
                if c["own"]:
                    tw_o = cv2.getTextSize("own", cv2.FONT_HERSHEY_SIMPLEX, tag, 1)[0][0]
                    add("own", x + tile - 8 - tw_o, y + 18, tag, INK)
                if c["fused_top1"]:
                    (_, th_t), bl_t = cv2.getTextSize("top1", cv2.FONT_HERSHEY_SIMPLEX, tag, 1)
                    add("f", x + 8, y + 18 + th_t + bl_t + 4, tag, INK)                       # under the `top1` tag
                if lay["kp"]:
                    add(kp_text(c["kp"]), x + 6, y + tile - 41, 0.3, INK, max_w=tile - 12)
                if c["d_px"] is not None:
                    add(f"d={c['d_px']:.0f}px", x + 6, y + tile - 30, 0.3, INK, max_w=tile - 12)
                if c["gap"] is not None:
                    add(f"gap {c['gap']}f", x + 6, y + tile - 19, 0.3, INK, max_w=tile - 12)
                add(" ".join(f"{l}{short(v)}" for l, v in zip("sme", c["parts"])), x + 6, y + tile - 8, 0.3, INK, max_w=tile - 12)
            y += row_h
    y += 10
    for t in legend_of(lay) + ([ORDER_TEXT] if len(lay["parts"]) > 1 else []):
        for line in wrap(t, W - 2 * PAD, 0.38):
            y += LINE
            add(line, PAD, y, 0.38, INK)
    return {"W": W, "H": y + 10, "tile": tile, "thumb": th, "x0": x0, "ctx_y": ctx_y, "texts": texts, "col_tiles": col_tiles, "rows": rows,
            "cells": cells, "row_h": row_h, "strip_h": strip_h}


def draw_sheet(lay: dict, k: int, tiles: _Tiles, context: Optional[np.ndarray] = None) -> np.ndarray:
    ctx_h = (context.shape[0] + PAD) if context is not None else 0
    g = sheet_geometry(lay, k, ctx_h)
    tile, th = g["tile"], g["thumb"]
    canvas = np.full((g["H"], g["W"], 3), BG, np.uint8)
    if context is not None:
        cw = min(context.shape[1], g["W"] - PAD)
        canvas[g["ctx_y"]:g["ctx_y"] + context.shape[0], PAD:PAD + cw] = context[:, :cw]
    for ct in g["col_tiles"]:
        parts = ct["gallery"]["track"].parts
        for (x, y), part in zip(ct["thumbs"], parts):
            canvas[y:y + th, x:x + th] = cv2.resize(tiles.get(part[0]), (th, th), interpolation=cv2.INTER_AREA)
            cv2.rectangle(canvas, (x - 1, y - 1), (x + th, y + th), ORANGE if ct["gallery"]["involved"] else GREY, 2 if ct["gallery"]["involved"] else 1)
    for r in g["rows"]:
        canvas[r["y"]:r["y"] + tile, r["x"]:r["x"] + tile] = tiles.get(r["row"]["crop"])
        cv2.rectangle(canvas, (r["x"] - 1, r["y"] - 1), (r["x"] + tile, r["y"] + tile), INK, 1)
    for ce in g["cells"]:
        x, y, c = ce["x"], ce["y"], ce["cell"]
        cv2.rectangle(canvas, (x, y), (x + tile - 1, y + tile - 1), cell_colour(c["score"]), -1)
        colour = {"pos": GREEN, "neg": RED, "unk": GREY}[c["kind"]]
        cv2.rectangle(canvas, (x, y), (x + tile - 1, y + tile - 1), colour, 7 if c["top1"] else 2)
        if c["own"]:
            dotted_rect(canvas, (x + 6, y + 6), (x + tile - 7, y + tile - 7), INK)
    for t in g["texts"]:
        _put(canvas, t["text"], (t["x"], t["y"]), t["scale"], t["colour"], t["thick"])
    return canvas


def write_video_sheets(out: Path, vid: str, jobs: Sequence[dict], *, model: str, params: dict, videos_dir: Optional[Path] = None,
                       annotation_dir: Optional[Path] = None, vindex: Optional[dict] = None, budget: Optional[int] = None) -> dict:
    """jobs: [{"prob", "tracks", "blocks", "ctx_frame", "ctx_crops", "stats": {...}}]. Writes sheets/<vid>/<problem_id>[_pK].jpg and index.md.
    Returns {"n", "dropped", "note", "entries"} like lag_sheets.write_video_sheets."""
    video, anns, note = context_source(videos_dir, annotation_dir, vid, vindex)
    dropped = 0
    if budget is not None and len(jobs) > max(budget, 0):
        dropped = len(jobs) - max(budget, 0)
        jobs = jobs[:max(budget, 0)]
    frames = read_frames(video, [j["ctx_frame"] for j in jobs]) if video is not None and jobs else {}
    d = Path(out) / "sheets" / vid
    entries = []
    for j in jobs:
        p, f = j["prob"], j["ctx_frame"]
        ctx_note = note or ("" if f in frames else f"context panel skipped: frame {f} of {video} could not be decoded")
        lay = sheet_layout(p, j["tracks"], j["blocks"], vid, model, params, ctx_note)
        ctx = None if ctx_note else context_panel(frames[f], j["ctx_crops"], [int(h) for h in p["hypo_ids"]], anns, f, lay["width"] - 2 * PAD)
        tiles = _Tiles(lay["tile"])
        d.mkdir(parents=True, exist_ok=True)
        for k in range(len(lay["parts"])):
            if not cv2.imwrite(str(d / part_name(p["problem_id"], k)), draw_sheet(lay, k, tiles, ctx), [cv2.IMWRITE_JPEG_QUALITY, 90]):
                raise RuntimeError(f"cannot write the sheet of {p['problem_id']}")
        entries.append({"problem_id": p["problem_id"], "type": p["type"], "T": int(p["frame"]), "hypo_ids": list(p["hypo_ids"]),
                        "gt_ids": list(p["gt_ids"]), "n_gallery": len(j["tracks"]), "n_parts": len(lay["parts"]), "note": ctx_note, **j["stats"]})
    if entries or dropped:
        parts = lambda e: "-" if e["n_parts"] == 1 else ", ".join(f"[p{k + 1}]({part_name(e['problem_id'], k)})" for k in range(1, e["n_parts"]))
        inv = params.get("direction") == "history_query"
        md = [f"# Recovery sheets: video {vid}", "", f"Model {model}. Direction {params.get('direction', 'post_query')}. " + (
              f"Queries = the history tracks (T-{params['window']}..T-1) of the involved hypotheses; gallery = post-event tracks (frames "
              f"T+{params['offset']}..T+{params['offset'] + params['post'] - 1}). Counts are over the history tracks of the involved hypotheses (the headline variant, no gate)."
              if inv else f"Queries = post-event crops of the involved hypotheses (frames "
              f"T+{params['offset']}..T+{params['offset'] + params['post'] - 1}); gallery = history tracks (T-{params['window']}..T-1). Counts are over all "
              "involved post-event crops of the problem (the headline variant, no gate), not only the rows shown.") + " A gallery of more than "
              "%d tracks is split in parts (`<problem>_p2.jpg`, ...). %s" % (MAX_COLS, ORDER_TEXT), ""]
        if note:
            md += [f"Note: {note}", ""]
        if dropped:
            md += [f"Note: {dropped} more sheet(s) of this video were not written (--max-sheets).", ""]
        md += ["| problem | type | T | hypotheses | GT ids | queries | scored | tracker correct | re-ID top-1 correct | corrected | harmed | gallery tracks | other parts |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        md += [f"| [{e['problem_id']}]({e['problem_id']}.jpg) | {e['type']} | {e['T']} | {e['hypo_ids']} | {e['gt_ids']} | {e['n_queries']} | "
               f"{e['n_scored']} | {e['own_correct']} | {e['top1_correct']} | {e['corrected']} | {e['harmed']} | {e['n_gallery']} | {parts(e)} |"
               for e in entries]
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"n": len(entries), "dropped": dropped, "note": note, "entries": entries}
