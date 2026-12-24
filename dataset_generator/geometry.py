"""Box geometry, ground point, class mapping, viewpoint and letterbox helpers (spec sections 2-5)."""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np


def ground_fraction(road_side: Optional[str], convention: str, fractions: dict) -> float:
    """Fraction of box width used for the ground x coordinate.

    snippet:     verge 0.25 (x + w/4), central 0.75 (x + 3w/4)   (spec section 3)
    alternative: fractions from config (existing get_distance_from_camera: verge 0.25, central 0.5)
    """
    is_verge = road_side == "verge"
    if convention == "snippet":
        return 0.25 if is_verge else 0.75
    if convention == "alternative":
        return float(fractions["verge"] if is_verge else fractions["central"])
    raise ValueError(f"unknown ground_convention {convention!r}")


def ground_point_px(box: dict, frac: float) -> tuple:
    """Pixel on the image used for the road projection: x = x + frac*w, y = y + h (box bottom)."""
    return (box["x"] + frac * box["w"], box["y"] + box["h"])


def is_cut_by_edge(box: dict, img_w: int, img_h: int) -> bool:
    return box["x"] <= 0 or box["y"] <= 0 or box["x"] + box["w"] >= img_w or box["y"] + box["h"] >= img_h


def passes_min_size(box: dict, min_px: float) -> bool:
    return box["w"] >= min_px and box["h"] >= min_px


def map_class(label: str, class_map: dict) -> Optional[str]:
    """CVAT label -> pipeline class; None if unmapped. Keys are matched case-insensitively."""
    if label is None:
        return None
    lower = {k.strip().lower(): v for k, v in class_map.items()}
    return lower.get(label.strip().lower())


def in_zone(cx: float, cy: float, zone: dict) -> bool:
    return zone["x"] <= cx <= zone["x"] + zone["w"] and zone["y"] <= cy <= zone["y"] + zone["h"]


def overlap_fraction(a: dict, b: dict) -> float:
    """Intersection area divided by the area of box a."""
    ix = max(0.0, min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"]))
    iy = max(0.0, min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"]))
    area = a["w"] * a["h"]
    return float(ix * iy / area) if area > 0 else 0.0


def velocity_xy(t, xy) -> Optional[np.ndarray]:
    """Velocity (per unit of t) of a line fitted through road positions xy (n, 2) at times t. None without two different times.

    Two neighbouring video frames are not enough to get the driving direction: the vehicle moves by less than the jitter of its box, and the
    direction flips. Give this function the positions of about one second.
    """
    t, xy = np.asarray(t, dtype=float), np.asarray(xy, dtype=float)
    if len(t) < 2 or np.ptp(t) <= 0:
        return None
    t = t - t.mean()
    return t @ xy / (t @ t)


def view_azimuth_deg(motion_xy, to_camera_xy) -> Optional[float]:
    """Which side of the vehicle the camera sees: signed angle in (-180, 180] from the driving direction to the line of sight.

    motion_xy: driving direction on the road plane. to_camera_xy: camera position minus vehicle position on the road plane, for THIS crop:
    the camera's optical axis is no substitute, it does not change while a vehicle drives past.
    0 = we see the front, 180 = the rear, 90 = the left side, -90 = the right side (road axes right-handed, z up).
    None when the vehicle does not move or stands under the camera.
    """
    m, r = np.asarray(motion_xy, dtype=float)[:2], np.asarray(to_camera_xy, dtype=float)[:2]
    if np.linalg.norm(m) < 1e-9 or np.linalg.norm(r) < 1e-6:
        return None
    return math.degrees(math.atan2(m[0] * r[1] - m[1] * r[0], float(m @ r)))


def viewpoint_bin(azimuth_deg: Optional[float], front_max_deg: float, rear_min_deg: float) -> str:
    """front / side / rear from the size of the angle; left and right are told apart by the sign of view_azimuth_deg."""
    if azimuth_deg is None or math.isnan(azimuth_deg):
        return "unknown"
    if abs(azimuth_deg) <= front_max_deg:
        return "front"
    if abs(azimuth_deg) >= rear_min_deg:
        return "rear"
    return "side"


def letterbox_matrix(box: dict, size: int) -> tuple:
    """Affine matrix that maps the box to a size x size canvas, scaled by max(w, h) and centred.

    Returns (M, scale, pad_x, pad_y). Pixels outside the frame become black (padding).
    """
    s = size / max(box["w"], box["h"])
    pad_x = int(round((size - box["w"] * s) / 2.0))  # integer pads, as stored in crop_transform
    pad_y = int(round((size - box["h"] * s) / 2.0))
    M = np.array([[s, 0.0, pad_x - box["x"] * s],
                  [0.0, s, pad_y - box["y"] * s]], dtype=np.float64)
    return M, s, pad_x, pad_y


def letterbox_crop(frame: np.ndarray, box: dict, size: int) -> tuple:
    M, s, pad_x, pad_y = letterbox_matrix(box, size)
    out = cv2.warpAffine(frame, M, (size, size), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return out, s, pad_x, pad_y


def sharpness(crop_bgr: np.ndarray) -> float:
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())
