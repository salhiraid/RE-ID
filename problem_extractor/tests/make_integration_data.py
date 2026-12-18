"""Mini input tree for the full-evaluation integration test: two videos (787 and a renamed copy 788) from example/.

  python -m problem_extractor.tests.make_integration_data --example example --out /tmp/fe_data

Writes <out>/{eval_all, tracking_all/<id>, annotation, calibration, videos, config.yaml} (the data stays outside the repo).
Each video is a synthetic 1920x1080 mp4v (894 frames, 30 fps): every tracked box is filled with a colour derived from the
GT annotation id matched by IoU (grey when unmatched), so a colour histogram separates the GT vehicles. A video file that
already exists is kept. Prints the config path.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from problem_extractor.annotations import annotation_id, load_annotations
from problem_extractor.parsers import parse_tracking, read_text

REPO = Path(__file__).resolve().parents[2]
SRC_ID, NEW_ID = "787", "788"
W, H, NF, FPS = 1920, 1080, 894, 30.0
GREY = (128, 128, 128)


def colour(aid) -> tuple:
    """BGR colour of an annotation id: a hue that is far from its neighbours', full saturation. None = grey."""
    if aid is None:
        return GREY
    hsv = np.array([[[(int(aid) * 37) % 180, 255, 220]]], dtype=np.uint8)
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def write_video(path: Path, tracking: dict, anns: dict) -> None:
    by_frame: dict = {}
    for h, frames in tracking.items():
        for f, p in frames.items():
            by_frame.setdefault(f, []).append(p)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert vw.isOpened(), "cv2 cannot write mp4v"
    blank = np.full((H, W, 3), 40, dtype=np.uint8)
    for f in range(NF):
        img = blank.copy()
        for p in sorted(by_frame.get(f, []), key=lambda p: p.y + p.h):  # far boxes first
            x, y = int(round(p.x)), int(round(p.y))
            cv2.rectangle(img, (x, y), (x + int(round(p.w)) - 1, y + int(round(p.h)) - 1),
                          colour(annotation_id(anns, f, (p.x, p.y, p.w, p.h))), -1)
        vw.write(img)
    vw.release()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="problem_extractor.tests.make_integration_data")
    ap.add_argument("--example", required=True, type=Path, help="folder with annotation/ calibration/ eval_all/ tracking_all/")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    ex, out = args.example.resolve(), args.out.resolve()
    if REPO in (out, *out.parents):
        raise SystemExit(f"--out must be outside the repo ({REPO})")
    for d in ("eval_all", f"tracking_all/{SRC_ID}", f"tracking_all/{NEW_ID}", "annotation", "calibration", "videos"):
        (out / d).mkdir(parents=True, exist_ok=True)

    # the eval files name the id in their file name and, as plain text, in the paths of the tracking file
    for f in sorted((ex / "eval_all").iterdir()):
        if f.suffix == ".txt":
            text = f.read_text(encoding="utf-8")
            (out / "eval_all" / f.name).write_text(text, encoding="utf-8")
            (out / "eval_all" / f.name.replace(SRC_ID, NEW_ID)).write_text(re.sub(rf"\b{SRC_ID}\b", NEW_ID, text), encoding="utf-8")
    # tracking, annotation and calibration contain no id (a "787" in them is a coordinate): copied unchanged
    for sub, ext in (("tracking_all", "txt"), ("annotation", "xml"), ("calibration", "xml")):
        src = ex / sub / SRC_ID / f"{SRC_ID}.{ext}" if sub == "tracking_all" else ex / sub / f"{SRC_ID}.{ext}"
        for vid in (SRC_ID, NEW_ID):
            dst = out / sub / vid / f"{vid}.{ext}" if sub == "tracking_all" else out / sub / f"{vid}.{ext}"
            shutil.copyfile(src, dst)

    tracking, _ = parse_tracking(read_text(out / "tracking_all" / SRC_ID / f"{SRC_ID}.txt") or "", 0)
    anns = load_annotations(out / "annotation" / f"{SRC_ID}.xml") or {}
    for vid in (SRC_ID, NEW_ID):
        video = out / "videos" / f"{vid}.mp4"
        if video.exists():
            print(f"{video} exists, kept", file=sys.stderr)
        elif vid == SRC_ID:
            write_video(video, tracking, anns)
        else:
            shutil.copyfile(out / "videos" / f"{SRC_ID}.mp4", video)  # same boxes, same colours

    cfg = {"csv": None, "eval_all": str(out / "eval_all"), "algo_root": str(out), "tracking_dir": None,
           "videos_dir": str(out / "videos"), "frame_base": 0, "out_dir": str(out / "pe_out"), "dataset_version": 2,
           "window_frames": 60, "candidates": True, "annotation_dir": str(out / "annotation"), "min_track_crops": 2,
           "crop_size": 224, "min_box_px": 32, "video_ids": None, "overwrite": False,
           "calibration_dir": str(out / "calibration"), "ground_convention": "snippet", "problems_dir": None,
           "split_mixed_tracks": True, "min_segment_crops": 3}
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(out / "config.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
