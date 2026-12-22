"""Synthetic fixture: one video with tracker predictions and eval_all outputs, written to a temp folder.

Hand-computed expectations (window_frames = 2, 60 frames, 640x360):
  hypo 7  (100,100,50,60)  edge-free          hypo 8  (300,150,60,80)
  hypo 9  (0,0,50,50)      cut by image edge  hypo 10 (300,300,20,20) too small (< 32 px)
  hypo 11 (400,50,60,80)   hypo 12 (200,250,40,60)   hypo 13 (500,200,60,90)
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
VID = "101"
W, H, NF, FPS = 640, 360, 60, 10.0

BOXES = {7: (100, 100, 50, 60), 8: (300, 150, 60, 80), 9: (0, 0, 50, 50), 10: (300, 300, 20, 20),
         11: (400, 50, 60, 80), 12: (200, 250, 40, 60), 13: (500, 200, 60, 90)}

ASSOC = "({7}, {1})\n({8}, {2})\n({9}, {3})\n({10}, {4})\n({11}, {5,6})\n({8}, {})\nnot a pair\n"
SWITCHES = "10: 7-->8\n20: 7-->11\n30: 9-->12\n40: 12-->13\n50: 10-->7\n10: 7-->8\n"
SWAPS = '% swap list\n"clip_101.mp4" 9 7\n"clip_101.mp4" 10 7\n"clip_101.mp4" 10 7\n'   # last old frame 9, first new frame 10 (listed twice: dedupe)
TRACK = ("Recall Missed GT ids (due to coverage) : 3;4\n"
         "Recall Missed GT ids (due to late init) : \n"
         "Recall Missed GT ids (due to Switch/Swap) : 5\n"
         "Number of missed GT ids (due to Switch/Swap) : 1\n"
         "Precision False hypo ids : 9;10\n")


def annotation_xml() -> str:
    """CVAT 1.1 style: annotation track 41 = hypo 7's box, 42 = hypo 8's box on every frame; track 43 has one
    outside frame (skipped) and is far from every hypo."""
    def boxes(box, frames, outside=()):
        x, y, w, h = box
        return "".join(f'<box frame="{f}" keyframe="1" outside="{int(f in outside)}" occluded="0" '
                       f'xtl="{x}" ytl="{y}" xbr="{x + w}" ybr="{y + h}" z_order="0"></box>' for f in frames)
    frames = range(NF)
    return ('<annotations><version>1.1</version>'
            f'<track id="41" label="car" source="manual">{boxes(BOXES[7], frames)}</track>'
            f'<track id="42" label="car" source="manual">{boxes(BOXES[8], frames)}</track>'
            f'<track id="43" label="car" source="manual">{boxes((0, 0, 10, 10), range(3), outside=(0, 1, 2))}</track>'
            '</annotations>\n')


def write_video(path: Path) -> None:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert vw.isOpened(), "cv2 cannot write mp4v"
    for i in range(NF):
        frame = np.full((H, W, 3), 4 * i, dtype=np.uint8)  # gray level encodes the frame index
        vw.write(frame)
    vw.release()


def prediction_line(frame: int, hid: int, box: tuple) -> str:
    """Exact line shape of the tracker export: frame id x y w h score category quality assoc [31 x: visibility x y] vx vy svx svy"""
    x, y, w, h = box
    return f"{frame} {hid} {x} {y} {w} {h} 0.9 car 1 2 [31 x: visibility {x} {y}] 1.5 -2.0 0.1 0.2"


# h2 of each switch in SWITCHES starts at the switch frame, as the tracker does: T = first frame of h2.
# 7 (h2 of "50: 10-->7") starts at 0, so that switch gets T = 0.
SWITCH_START = {8: 10, 11: 20, 12: 30, 13: 40}


def tracking_text(starts=None) -> str:
    lines = ["# frame id x y w h score category quality assoc [31 x: visibility x y] vx vy svx svy"]
    starts = starts or {}
    for hid, box in BOXES.items():
        for f in range(starts.get(hid, 0), NF):
            lines.append(prediction_line(f, hid, box))
    return "\n".join(lines) + "\n"


def make_fixture(root: Path, with_video: bool = True) -> dict:
    """Create root/{csv, video, tracking_all/exp1/101.txt, eval_all/all/...}. Returns the paths."""
    root.mkdir(parents=True, exist_ok=True)
    video = root / "videos" / f"{VID}.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    if with_video:
        write_video(video)
    algo = root / "algo"
    (algo / "tracking_all" / "exp1").mkdir(parents=True, exist_ok=True)
    (algo / "tracking_all" / "exp1" / f"{VID}.txt").write_text(tracking_text(SWITCH_START), encoding="utf-8")
    edir = algo / "eval_all" / "all"
    edir.mkdir(parents=True, exist_ok=True)
    (edir / f"{VID}_vehicle.list_associations.txt").write_text(ASSOC, encoding="utf-8")
    (edir / f"{VID}.significant_switchs.txt").write_text(SWITCHES, encoding="utf-8")
    (edir / f"{VID}_vehicle.swaps.txt").write_text(SWAPS, encoding="utf-8")
    (edir / f"{VID}.track.txt").write_text(TRACK, encoding="utf-8")
    (root / "annotation").mkdir(parents=True, exist_ok=True)
    (root / "annotation" / f"{VID}.xml").write_text(annotation_xml(), encoding="utf-8")
    csv_path = root / "videos.csv"
    csv_path.write_text(f"id,Video_file\n{VID},videos/{VID}.mp4\n", encoding="utf-8")
    return {"csv": csv_path, "algo_root": algo, "video": video, "root": root}


def write_config(path: Path, paths: dict, out_dir: Path, **extra) -> Path:
    """Config for the fixture: eval_all points at algo/eval_all (its all/ subfolder is used), tracking via algo_root."""
    import yaml
    cfg = {"csv": str(paths["csv"]), "eval_all": str(paths["algo_root"] / "eval_all"),
           "annotation_dir": str(paths["root"] / "annotation"),
           "algo_root": str(paths["algo_root"]), "videos_dir": str(paths["root"] / "videos"),
           "out_dir": str(out_dir), "frame_base": 0,
           "window_frames": 2, "crop_size": 224, "min_box_px": 32, "video_ids": None, "overwrite": False,
           "dataset_version": 1}  # the old tests check problem_set; v2 is tested in test_v2.py
    cfg.update(extra)
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path
