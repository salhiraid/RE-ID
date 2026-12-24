"""Load a finished set. Standard library only: training needs nothing of the builder."""
from __future__ import annotations

import csv
from pathlib import Path


def read_dataset(root, split: str) -> list[dict]:
    """The crops of one split after the corrections in vehicles.csv: keep = 0 drops a vehicle, merge_into = <pid> joins two that are one vehicle.
    Rows: path, pid, gid, video, view, azimuth (or None), frame (or None), box_w, box_h, synthetic (a generated view: never part of val, gone when its
    file was deleted)."""
    root = Path(root)
    with open(root / "vehicles.csv", newline="", encoding="utf-8") as f:
        info = {int(r["pid"]): r for r in csv.DictReader(f)}

    def final(pid, seen=()):
        to = (info[pid]["merge_into"] or "").strip()
        if not to:
            return pid
        if int(to) not in info or pid in seen:
            raise ValueError(f"{root}/vehicles.csv: pid {pid} has a bad merge_into {to!r}")
        if info[int(to)]["split"] != info[pid]["split"]:
            raise ValueError(f"{root}/vehicles.csv: pid {pid} and {to} are in different splits; set keep = 0 for one of them")
        return final(int(to), (*seen, pid))

    out = []
    with open(root / "crops.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pid = int(r["pid"])
            if r["split"] != split or info[pid]["keep"].strip() == "0" or info[final(pid)]["keep"].strip() == "0":
                continue
            synthetic = r.get("synthetic") == "1"
            if synthetic and (split != "train" or not (root / r["file"]).is_file()):  # a person deletes the file of a wrong view
                continue
            pid = final(pid)
            out.append({"path": root / r["file"], "pid": pid, "gid": int(info[pid]["gid"]), "video": r["video"], "view": r["view"],
                        "frame": int(r["frame"]) if r["frame"] else None, "box_w": float(r["box_w"]), "box_h": float(r["box_h"]),
                        "azimuth": float(r["azimuth"]) if r.get("azimuth") else None, "synthetic": synthetic})
    return out
