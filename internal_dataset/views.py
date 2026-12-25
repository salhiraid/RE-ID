"""Which side of the vehicle a crop shows, and the choice of a few different views per vehicle.

The angle is dataset_generator.geometry.view_azimuth_deg: driving direction against the line of sight (vehicle -> camera), signed. It is computed
again here and not read from meta.json, because a track_set has none and sets built with generator 0.1.0 hold a wrong one (measured from the
camera's optical axis, constant while a car drives past).

The camera's ground position is not in meta.json. It follows from the road positions P and the camera distances d of the crops of one video:
|P - C|^2 + H^2 = d^2 is linear in (C, |C|^2 + H^2). No calibration file is needed.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from dataset_generator.geometry import velocity_xy, view_azimuth_deg

SECTORS = ("front", "front_left", "left", "rear_left", "rear", "rear_right", "right", "front_right")  # 45 degrees each, centred on 0, 45, ...


def solve_camera(pos, dist) -> np.ndarray | None:
    """(x, y, height) of the camera from road positions (n, 2) and distances (n,); None when the points do not determine it."""
    pos, dist = np.asarray(pos, float), np.asarray(dist, float)
    if len(pos) < 6:
        return None
    mean = pos.mean(0)
    p = pos - mean
    if np.linalg.svd(p, compute_uv=False)[-1] / np.sqrt(len(p)) < 0.3:  # all positions on one line: the camera could be on either side of it
        return None
    a = np.c_[2 * p, -np.ones(len(p))]
    x, *_ = np.linalg.lstsq(a, (p ** 2).sum(1) - dist ** 2, rcond=None)
    h2 = x[2] - x[0] ** 2 - x[1] ** 2
    if h2 <= 0:
        return None
    err = np.abs(np.sqrt(((p - x[:2]) ** 2).sum(1) + h2) - dist)
    return np.array([x[0] + mean[0], x[1] + mean[1], np.sqrt(h2)]) if np.median(err) < 0.25 else None


def headings(t, pos, window_s: float, min_speed: float) -> list:
    """Unit driving direction per crop, from a line fit over +-window_s; a stopped vehicle keeps its nearest known direction."""
    t, pos = np.asarray(t, float), np.asarray(pos, float)
    out: list = [None] * len(t)
    for i in range(len(t)):
        near = np.abs(t - t[i]) <= window_s
        v = velocity_xy(t[near], pos[near])
        if v is None:
            continue
        speed = np.linalg.norm(v)
        if speed >= min_speed:
            out[i] = v / speed
    known = [i for i, h in enumerate(out) if h is not None]
    return [out[min(known, key=lambda j: abs(j - i))] for i in range(len(t))] if known else out


def sector(azimuth: float | None) -> str:
    return "unknown" if azimuth is None else SECTORS[int(round(azimuth / 45.0)) % 8]


def set_azimuths(crops, window_s: float = 0.5, min_speed: float = 1.0) -> dict:
    """Fill Crop.azimuth / Crop.view of every crop with a road position. Returns {video: camera (x, y, h) or None}."""
    by_video, cams = defaultdict(list), {}
    for c in crops:
        if c.pos is not None and c.dist is not None and c.time_s is not None:
            by_video[c.video].append(c)
    for vid, cs in by_video.items():
        cam = cams[vid] = solve_camera([c.pos for c in cs], [c.dist for c in cs])
        if cam is None:
            continue
        tracks = defaultdict(list)
        for c in cs:
            tracks[c.vehicle or f"track {c.track}"].append(c)
        for tr in tracks.values():
            tr.sort(key=lambda c: c.time_s)
            for c, h in zip(tr, headings([c.time_s for c in tr], [c.pos for c in tr], window_s, min_speed)):
                if h is not None:
                    c.azimuth = view_azimuth_deg(h, cam[:2] - np.asarray(c.pos))
                    c.view = sector(c.azimuth)
    return cams


def described_azimuths(crops, attributes: dict) -> None:
    """Crops without a measured angle take the side that `describe` saw, in steps of 45 degrees."""
    for c in crops:
        az = attributes.get(c.uid, {}).get("azimuth")
        if c.azimuth is None and az is not None:
            c.azimuth, c.view = float(az), sector(float(az))


def quality(c) -> float:
    """Larger is better: resolution in octaves above 32 px, minus one octave when occluded."""
    return (np.log2(max(min(c.size), 1.0) / 32.0) if c.size else 0.0) - (1.0 if c.occluded else 0.0)


def view_distance(a, b) -> float:
    """How different two crops of one vehicle look, about 1 per clear change: 45 degrees or 0.3 of cosine between the encoder features (the larger one:
    a described angle is a multiple of 45 degrees, equal for two different photos of one side), a factor 2 in size, half of the keypoints, 2 s."""
    look = 0.0
    if a.azimuth is not None and b.azimuth is not None:
        look = abs((a.azimuth - b.azimuth + 180) % 360 - 180) / 45.0
    if a.feat is not None and b.feat is not None:
        look = max(look, (1 - float(a.feat @ b.feat)) / 0.3)
    d = look ** 2
    if a.size and b.size:
        d += np.log2(max(a.size) / max(b.size)) ** 2
    if a.visible is not None and b.visible is not None and (a.visible | b.visible).any():
        d += (2 * (1 - (a.visible & b.visible).sum() / (a.visible | b.visible).sum())) ** 2
    if a.time_s is not None and b.time_s is not None:
        d += min(abs(a.time_s - b.time_s) / 2.0, 1.0) ** 2
    return float(np.sqrt(d))


def select_views(crops, k: int, min_dist: float = 0.25, max_occluded: float = 0.25) -> list:
    """At most k crops that differ as much as possible: start with the best one, then always add the crop farthest from the chosen ones.
    Stops when the next crop would be a near-duplicate (< min_dist). At most max_occluded of k are occluded crops."""
    pool = list(crops)
    if not pool:
        return []
    chosen = [max(pool, key=lambda c: (quality(c), -(c.frame or 0)))]
    gap = np.array([view_distance(c, chosen[0]) for c in pool])
    n_occ, cap = int(bool(chosen[0].occluded)), max(1, int(max_occluded * k))
    while len(chosen) < k:
        ok = np.array([not (c.occluded and n_occ >= cap) for c in pool])
        score = np.where(ok, gap, -1.0)
        i = int(score.argmax())
        if score[i] < min_dist:
            break
        chosen.append(pool[i])
        n_occ += bool(pool[i].occluded)
        gap = np.minimum(gap, [view_distance(c, pool[i]) for c in pool])
    return sorted(chosen, key=lambda c: (c.frame or 0, c.uid))


def azimuth_span(crops) -> float:
    """Degrees covered by the views of one vehicle: 360 minus the largest empty arc."""
    az = np.sort([c.azimuth % 360 for c in crops if c.azimuth is not None])
    return 0.0 if len(az) < 2 else float(360 - np.diff(np.r_[az, az[0] + 360]).max())
