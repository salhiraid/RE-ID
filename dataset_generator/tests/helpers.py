"""Shared test helpers: a camera consistent with the calibration XML, and synthetic inputs."""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "dataset_generator.yaml"

W, H = 640, 360
# MESTA parameters of the synthetic camera (lengths in mm for sensor/focal, metres for positions, degrees for angles)
MESTA = {
    "cam[context]/cam_sensor_width": "6.4",
    "cam[context]/cam_sensor_height": "3.6",
    "cam[context]/image_width": str(W),
    "cam[context]/image_height": str(H),
    "cam[context]/focal": "4.0",
    "cam[context]/dist_l1": "0.0",
    "cam[context]/road_dist": "15.0",
    "cam[context]/z": "6.0",
    "cam[context]/azimuth": "90.0",
    "cam[context]/elevation": "20.0",
    "cam[context]/roll": "0.0",
    "cam[context]/road_side": "central",
    "cam[context]/camera_dir": "approach",
    "lane/lane_count": "2",
    "lane[a]/width": "3.5",
    "lane[b]/width": "3.5",
}


def calibration_root(width=W, height=H, road_side="central"):
    params = dict(MESTA, **{"cam[context]/image_width": str(width),
                            "cam[context]/image_height": str(height),
                            "cam[context]/road_side": road_side})
    root = ET.Element("calibration")
    for k, v in params.items():
        ET.SubElement(root, "parameter", name=k, value=v)
    return root


def camera(road_side="central"):
    from dataset_generator.calib import calibration_from_root
    return calibration_from_root(calibration_root(road_side=road_side)).camera


def write_calibration(path: Path, road_side="central", width=W, height=H):
    ET.ElementTree(calibration_root(width, height, road_side)).write(path, encoding="utf-8", xml_declaration=True)


def write_video(path: Path, n_frames: int, fps: float = 10.0, seed: int = 0, size=(W, H)):
    rng = np.random.default_rng(seed)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert vw.isOpened(), "cv2 cannot write mp4v"
    for _ in range(n_frames):
        frame = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
        vw.write(frame)
    vw.release()


def box_for_ground(P, frac, w, h):
    """CVAT-style box (xtl, ytl, xbr, ybr) whose ground point (x + frac*w, y + h) projects onto road point P."""
    u, v = camera().project(P)
    x = u - frac * w
    y = v - h
    return x, y, x + w, y + h


def write_cvat(path: Path, tracks: list, ignore: list = (), width=W, height=H):
    """tracks: list of dict(id, label, boxes=[(frame, xtl, ytl, xbr, ybr, outside, occluded)])."""
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    ET.SubElement(meta, "original_size", width=str(width), height=str(height))
    for tr in list(tracks) + list(ignore):
        el = ET.SubElement(root, "track", id=str(tr["id"]), label=tr["label"], source="manual")
        for (fr, x0, y0, x1, y1, outside, occ) in tr["boxes"]:
            ET.SubElement(el, "box", frame=str(fr), xtl=f"{x0:.2f}", ytl=f"{y0:.2f}",
                          xbr=f"{x1:.2f}", ybr=f"{y1:.2f}", occluded=str(int(occ)),
                          outside=str(int(outside)), keyframe="1", z_order="0")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def base_config(dataset_root: Path, out_dir: Path, mode="full") -> dict:
    with open(CONFIG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    cfg["dataset_root"] = str(dataset_root)
    cfg["out_dir"] = str(out_dir)
    cfg["mode"] = mode
    return cfg
