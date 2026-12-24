"""Review sheets: one row per vehicle, look-alikes of one group next to each other, so that a wrong label is visible at a glance."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

CELL, TEXT_W, ROWS = 112, 230, 10


def _fit(img: np.ndarray) -> np.ndarray:
    s = (CELL - 4) / max(img.shape[:2])
    img = cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    out = np.full((CELL, CELL, 3), 255, np.uint8)
    y, x = (CELL - img.shape[0]) // 2, (CELL - img.shape[1]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    return out


def _put(img, text, x, y, scale=0.42, colour=(30, 30, 30)):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def write_sheets(root: Path, vehicles: list[dict], crops: list[dict]) -> int:
    """sheets/<split>_<n>.jpg and sheets/index.md. Rows are ordered by group and video; a line separates two groups."""
    folder, by_pid = Path(root) / "sheets", defaultdict(list)
    folder.mkdir()
    for c in crops:
        by_pid[c["pid"]].append(c)
    width, n, index = TEXT_W + CELL * max(len(v) for v in by_pid.values()), 0, ["# Review sheets", "", "Correct mistakes in `vehicles.csv`:", "",
        "- a row that mixes two vehicles, or is not usable: `keep` = 0", "- two rows that are the same vehicle: `merge_into` = the pid of the other row",
        "- a wrong colour or look-alike group: edit `colour` / `gid`", "", "| sheet | pids |", "|---|---|"]
    for split in ("train", "val"):
        rows = [v for v in vehicles if v["split"] == split]
        for start in range(0, len(rows), ROWS):
            page, prev = [], None
            for v in rows[start:start + ROWS]:
                row = np.full((CELL + 14, width, 3), 255, np.uint8)
                if prev is not None and prev != v["gid"]:
                    row[0] = 0
                prev = v["gid"]
                _put(row, f"pid {v['pid']}", 6, 22, 0.6)
                for k, t in enumerate((f"group {v['gid']}  ({v['lookalikes_in_video']} alike here)", f"{v['colour']} {v['colour_conf']}  {v['type']}",
                                       f"video {v['video']}"[:32] if v["video"] else "",
                                       f"{v['make']} {v['model']} {v['years']}"[:32], f"views {v['n_views']}  span {v['azimuth_span']}")):
                    _put(row, t, 6, 44 + 18 * k)
                for k, c in enumerate(by_pid[v["pid"]]):
                    x = TEXT_W + k * CELL
                    row[1:CELL + 1, x:x + CELL] = _fit(cv2.imread(str(Path(root) / c["file"])))
                    _put(row, f"{c['view']} f{c['frame']}", x + 2, CELL + 11, 0.32, (90, 90, 90))
                page.append(row)
            name = f"{split}_{start // ROWS + 1:03d}.jpg"
            cv2.imwrite(str(folder / name), np.concatenate(page), [cv2.IMWRITE_JPEG_QUALITY, 88])
            index.append(f"| [{name}]({name}) | {rows[start]['pid']} - {rows[min(start + ROWS, len(rows)) - 1]['pid']} |")
            n += 1
    (folder / "index.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    return n
