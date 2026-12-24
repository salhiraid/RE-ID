"""Colour, body type and relative size of a vehicle.

Colour has two sources, multiplied: a rule on the pixels (needs nothing, works everywhere) and, when it was fitted, a linear probe on the
encoder features trained with the colour / type labels that VeRi-776 ships for every vehicle (train_label.xml):

    python -m internal_dataset probe --veri $VERI_ROOT --out probe.npz      # also prints the accuracy of probe AND pixel rule on held-out vehicles

The pixel rule compares the body with the road seen in the bottom corners of the crop (asphalt is about neutral grey), so a cloudy or yellow
scene shifts both. In a scene without colour (infrared, sodium light) the colour is unknown, not "grey".
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

COLOURS = ("white", "silver_gray", "black", "red", "blue", "green", "yellow", "brown_beige")
VERI_COLOURS = ("yellow", "yellow", "green", "silver_gray", "red", "blue", "white", "brown_beige", "brown_beige", "black")  # colorID 1..10
VERI_TYPES = ("sedan", "suv", "van", "hatchback", "mpv", "pickup", "bus", "truck", "estate")  # typeID 1..9
# Lab hue angle (degrees) of the body paints; brown_beige shares the orange hues and is told apart by its weak or dark colour
HUES = {"red": 28.0, "yellow": 85.0, "green": 150.0, "blue": 270.0}
_i = {c: k for k, c in enumerate(COLOURS)}
_NEAR = np.eye(len(COLOURS))  # paints that light confuses: white - silver/grey - black, grey - beige, blue/brown - black
for _a, _b in (("white", "silver_gray"), ("silver_gray", "black"), ("silver_gray", "brown_beige"), ("blue", "black"), ("brown_beige", "black")):
    _NEAR[_i[_a], _i[_b]] = _NEAR[_i[_b], _i[_a]] = 0.4


def _lab(bgr) -> np.ndarray:
    return cv2.cvtColor(np.asarray(bgr, np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def pixel_colour(bgr: np.ndarray) -> np.ndarray:
    """Probability per COLOURS of one crop without padding. Uniform = no idea."""
    img = cv2.resize(bgr, (64, 64), interpolation=cv2.INTER_AREA)
    lab = _lab(img)
    corner = np.concatenate([lab[54:, :10].reshape(-1, 3), lab[54:, -10:].reshape(-1, 3)])
    road = np.median(corner, axis=0)
    if np.hypot(road[1], road[2]) < 20:  # neutral enough to be road or shadow: remove its colour cast
        lab[..., 1:] -= road[1:]
    yy, xx = np.mgrid[0:64, 0:64]
    body = lab[((xx - 31.5) / 26) ** 2 + ((yy - 35) / 20) ** 2 <= 1]  # central ellipse: little road, no corners
    light, chroma = body[:, 0], np.hypot(body[:, 1], body[:, 2])
    p = np.full(len(COLOURS), 1e-3)
    painted = (chroma > 18) & (light > 12)
    if painted.mean() > 0.3:  # lamps, plates and stickers are smaller than this
        hue = np.degrees(np.arctan2(body[painted, 2], body[painted, 1])) % 360
        w = chroma[painted]
        for name, h0 in HUES.items():
            d = np.abs((hue - h0 + 180) % 360 - 180)
            p[_i[name]] += (w * np.exp(-0.5 * (d / 28) ** 2)).sum() / w.sum()
        warm = np.median(np.abs((hue - 65 + 180) % 360 - 180)) < 40
        if warm and (np.median(chroma[painted]) < 32 or np.median(light[painted]) < 38):
            p[_i["brown_beige"]] += p[_i["red"]] + p[_i["yellow"]]
            p[[_i["red"], _i["yellow"]]] *= 0.3
    else:
        # The 70th percentile skips windows, tyres and shadows. A road at L = 55 is the reference exposure;
        # a bright scene is corrected less, because white is already saturated and the corners may show a bright vehicle instead of road.
        value = np.percentile(light, 70) * np.clip(55.0 / max(road[0], 1.0), 0.85, 1.25)
        for name, l0 in (("black", 18.0), ("silver_gray", 55.0), ("white", 90.0)):
            p[_i[name]] += np.exp(-0.5 * ((value - l0) / 14) ** 2)
        soft = np.median(chroma)
        if soft > 9:  # weakly tinted: beige or a dark blue
            hue = np.degrees(np.arctan2(np.median(body[:, 2]), np.median(body[:, 1]))) % 360
            p[_i["brown_beige" if 30 < hue < 110 else "blue" if 220 < hue < 310 else "silver_gray"]] += 0.5
    return p / p.sum()


def is_monochrome(crops_bgr) -> bool:
    """True when a set of crops of one video has practically no colour anywhere (infrared or night)."""
    c = [np.percentile(np.hypot(*np.moveaxis(_lab(cv2.resize(i, (32, 32)))[..., 1:], -1, 0)), 90) for i in crops_bgr]
    return len(c) >= 10 and np.percentile(c, 90) < 8


def combine(probs) -> np.ndarray:
    """Evidence of several crops (or sources): product of the probabilities, tempered by the number of crops because they are not independent."""
    logp = np.log(np.asarray(probs) + 1e-3)
    p = np.exp((logp.sum(0) / np.sqrt(len(logp))) - (logp.sum(0) / np.sqrt(len(logp))).max())
    return p / p.sum()


def compatible(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """0..1: could two vehicles with colour probabilities p (n, 8) and q (m, 8) have the same paint, given what the light confuses."""
    p, q = np.atleast_2d(p), np.atleast_2d(q)
    n = lambda x: np.sqrt(np.einsum("ij,jk,ik->i", x, _NEAR, x))  # noqa: E731
    return (p @ _NEAR @ q.T) / n(p)[:, None] / n(q)[None, :]


def relative_sizes(crops) -> dict:
    """{uid: height x distance / median of the video}: about 1 for a car, 1.3 and more for vans and trucks; needs no focal length."""
    raw, out = {}, {}
    for c in crops:
        if c.size and c.dist:
            raw.setdefault(c.video, []).append((c.uid, c.size[1] * c.dist))
    for rows in raw.values():
        med = np.median([v for _, v in rows])
        out.update({u: float(v / med) for u, v in rows})
    return out


# ---- linear probe on encoder features ---------------------------------------------------------------------------------

def read_veri_labels(xml_path) -> dict:
    """{image name: (vehicle id, colorID, typeID)} from train_label.xml / test_label.xml (declared gb2312, which expat cannot read)."""
    text = re.sub(r"<\?xml[^>]*\?>", "", Path(xml_path).read_bytes().decode("gb18030", errors="replace"))
    return {e.get("imageName"): (e.get("vehicleID"), int(e.get("colorID")), int(e.get("typeID"))) for e in ET.fromstring(text).iter("Item")}


def _unit(x):
    x = np.asarray(x, np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fit_linear(x, y, n_classes: int, ridge: float = 1e-3) -> np.ndarray:
    """Class-balanced ridge regression to one-hot targets on unit features -> weights (D + 1, n_classes)."""
    x, y = np.c_[_unit(x), np.ones(len(x))], np.asarray(y)
    w = 1.0 / np.maximum(np.bincount(y, minlength=n_classes), 1)[y]
    a = (x * w[:, None]).T @ x
    a[np.diag_indices_from(a)] += ridge
    return np.linalg.solve(a, (x * w[:, None]).T @ np.eye(n_classes)[y])


def predict_linear(w, x, sharpness: float = 8.0) -> np.ndarray:
    s = np.c_[_unit(x), np.ones(len(x))] @ w * sharpness
    p = np.exp(s - s.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def fit_probe(feats, vehicles, colour_ids, type_ids, seed: int = 0) -> dict:
    """Fit on 80 % of the vehicles, measure on the other 20 % (never the same vehicle on both sides), refit on all."""
    colour = np.array([_i[VERI_COLOURS[c - 1]] for c in colour_ids])
    kind, vehicles = np.asarray(type_ids) - 1, np.asarray(vehicles)
    ids = np.unique(vehicles)
    test = np.isin(vehicles, np.random.default_rng(seed).permutation(ids)[: max(1, len(ids) // 5)])
    out = {"test": test, "colour_true": colour}
    for name, y, n in (("colour", colour, len(COLOURS)), ("type", kind, len(VERI_TYPES))):
        pred = predict_linear(fit_linear(feats[~test], y[~test], n), feats[test])
        out[f"{name}_accuracy"] = float((pred.argmax(1) == y[test]).mean())
        out[name] = fit_linear(feats, y, n)
    return out
