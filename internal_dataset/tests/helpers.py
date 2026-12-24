"""A synthetic road scene with known answers: boxes on wheels, seen by the calibrated test camera of dataset_generator.

Each vehicle has a paint, a body height and a personal mark (a two-colour sticker), and every side has its own pattern, so that the look of a
crop depends on the paint, the side that is visible and the individual. toy_encode is an encoder that sees exactly this.
Nothing here says how well a real encoder works on real vehicles; it only checks the logic of the pipeline.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from dataset_generator.tests.helpers import camera

PAINT = {"white": (235, 235, 235), "black": (25, 25, 25), "red": (40, 30, 190), "blue": (170, 70, 30), "silver_gray": (135, 135, 135)}
SIDE_MARK = {"front": (0, 200, 200), "left": (200, 0, 200), "rear": (0, 0, 220), "right": (200, 200, 0)}
FPS = 10.0


def true_azimuth(cam_xy, pos, heading) -> float:
    r = np.asarray(cam_xy) - np.asarray(pos)
    h = np.asarray(heading, float)
    return float(np.degrees(np.arctan2(h[0] * r[1] - h[1] * r[0], h @ r)))


def draw(paint: str, azimuth: float, mark, w: int, h: int, rng) -> np.ndarray:
    """A w x h vehicle: road in the lower corners, body, dark windows, the marks of the visible sides (as wide as they are visible), the sticker."""
    img = np.full((h, w, 3), 128, np.uint8)
    cv2.rectangle(img, (int(0.06 * w), int(0.08 * h)), (int(0.94 * w), int(0.86 * h)), PAINT[paint], -1)
    cv2.rectangle(img, (int(0.2 * w), int(0.12 * h)), (int(0.8 * w), int(0.3 * h)), (40, 40, 40), -1)
    x = 0.1 * w
    for side, centre in (("front", 0), ("left", 90), ("rear", 180), ("right", -90)):
        see = max(0.0, np.cos(np.radians(azimuth - centre)))
        cv2.rectangle(img, (int(x), int(0.78 * h)), (int(x + 0.38 * w * see), int(0.86 * h)), SIDE_MARK[side], -1)
        x += 0.4 * w * see
    for k, c in enumerate(mark):
        cv2.rectangle(img, (int((0.38 + 0.12 * k) * w), int(0.45 * h)), (int((0.5 + 0.12 * k) * w), int(0.6 * h)), [int(v) for v in c], -1)
    img = img * rng.uniform(0.92, 1.08)  # exposure
    return np.clip(img + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)


def toy_encode(images) -> np.ndarray:
    out = []
    for im in images:
        s = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 - 0.5
        body, mark, sides = s[11:13, 4:28].mean((0, 1)), s[15:19, 12:20].reshape(4, 2, 4, 3).mean((0, 2)), s[25:27, 3:29].mean(0)
        out.append(np.r_[3.0 * body, 0.35 * mark.ravel(), 0.12 * sides.ravel(), 0.4])
    return np.stack(out)


def make_scene(root, videos=4, per_video=8, seed=0, tracker=False) -> dict:
    """videos/<id>/meta.json + letterboxed 224 crops in the layout of dataset_generator (tracker=False) or of a track_set (tracker=True, where
    the vehicles 1 and 2, 3 and 4, ... of every video meet half way and swap their tracker ids). Returns {vehicle: {"paint", "video", "azimuth": {frame: deg}}}."""
    root, rng, truth = Path(root), np.random.default_rng(seed), {}
    cam = camera("central")
    c3 = np.asarray(cam.extrinsics.translation, float)
    paints = list(PAINT)
    for v in range(videos):
        vid, tracks = f"vid{v}", {}
        for k in range(per_video):
            paint = paints[(k // 2 + v) % len(paints)]  # vehicles 2m and 2m + 1 of a video are look-alikes
            mark = rng.integers(0, 256, (2, 3))
            side = 1 if k % 4 < 2 else -1  # approaching left of the camera, or receding on its right
            lane, speed, height = -side * (4.0 + 1.5 * (k % 2)), 10.0 + rng.uniform(-1, 0.5), 1.5 + 0.02 * k
            start, name = 10 * (k // 2), f"{vid}:{k + 1}"
            truth[name] = {"paint": paint, "video": vid, "azimuth": {}}
            for i in range(28):
                y = c3[1] + (30.0 - speed * i / FPS if side > 0 else 3.0 + speed * i / FPS)
                pos, frame = np.array([c3[0] + lane, y, 0.0]), start + i
                dist = float(np.linalg.norm(c3 - pos))
                az = true_azimuth(c3[:2], pos[:2], (0, -side))
                long_side = 1.8 + 2.6 * abs(np.sin(np.radians(az)))
                w, h = 420 * long_side / dist, 420 * height / dist
                if min(w, h) < 20:
                    continue
                truth[name]["azimuth"][frame] = az
                s = 224 / max(w, h)
                img = draw(paint, az, mark, max(8, round(w * s)), max(8, round(h * s)), rng)
                px, py = (224 - img.shape[1]) // 2, (224 - img.shape[0]) // 2
                full = np.zeros((224, 224, 3), np.uint8)
                full[py:py + img.shape[0], px:px + img.shape[1]] = img
                hyp = k + 1
                if tracker and i >= 14:
                    hyp = k + 2 if k % 2 == 0 else k
                rel = f"crops/{k + 1}/{frame}.jpg"
                path = root / "videos" / vid / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), full, [cv2.IMWRITE_JPEG_QUALITY, 95])
                crop = {"crop_file": rel, "frame": frame, "timestamp_s": frame / FPS, "bbox": [900 * k + (900 if k % 2 == 0 and 12 <= i <= 15 else 0), 0, w, h], "crop_transform": {"pad_x": px, "pad_y": py},
                        "position_road_m": [round(float(pos[0]), 4), round(float(pos[1]), 4)], "position_reliable": True, "distance_m": round(dist, 3),
                        "occluded_annot": bool(i % 9 == 4), "identity_id": str(k + 1)}
                tracks.setdefault(hyp if tracker else k + 1, []).append(crop)
        meta = {"video_id": vid, "tracks": []}
        if tracker:
            meta.update(track_set_version=2, site=vid)
        for t, cs in sorted(tracks.items()):
            if not tracker:
                for c in cs:
                    del c["identity_id"]
            meta["tracks"].append({"track_id": t, "crops": sorted(cs, key=lambda c: c["frame"]), **({"hypo_id": t} if tracker else {})})
        (root / "videos" / vid / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return truth


# ---- loose photos ----------------------------------------------------------------------------------------------------------

MODELS = {("peugeot", "208"): 1.5, ("renault", "clio"): 1.9, ("volkswagen", "golf"): 2.3, ("dacia", "duster"): 1.2, ("fiat", "ducato"): 0.95}  # width / height


def photo_encode(images) -> np.ndarray:
    """Like toy_encode, but the visible side weighs more than the individual, as in a real encoder: two similar cars from the front are closer than
    the front and the rear of one car."""
    out = []
    for im in images:
        s = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 - 0.5
        body, mark, sides = s[11:13, 4:28].mean((0, 1)), s[15:19, 12:20].reshape(4, 2, 4, 3).mean((0, 2)), s[25:27, 3:29].mean(0)
        out.append(np.r_[2.0 * body, 1.0 * mark.ravel(), 0.9 * np.repeat(sides, 2) / np.sqrt(2) * 1.6, 2.0 * np.log(im.shape[1] / im.shape[0]), 0.6])
    return np.stack(out)


def draw_photo(v: dict, azimuth: float, rng, h=150) -> np.ndarray:
    return draw(v["paint"], azimuth, v["mark"], round(h * v["shape"]), h, rng)


def make_photos(root, work, vehicles=60, seed=0, wrong_model=0.05, unknown=0.1) -> tuple[dict, dict]:
    """<root>/<photo>_<n>.jpg: every vehicle has 1 to 5 photos from random sides, and some pictures show two vehicles. Writes the descriptions that a
    vision-language model would give, with mistakes. Returns ({uid: vehicle}, {vehicle: how it looks})."""
    root, work, rng = Path(root), Path(work), np.random.default_rng(seed)
    root.mkdir(parents=True)
    work.mkdir(parents=True, exist_ok=True)
    looks, truth, shots, lines = {}, {}, [], []
    names, paints = list(MODELS), list(PAINT)
    for k in range(vehicles):
        model = names[(k // 6) % len(names)]
        looks[f"car{k}"] = {"model": model, "shape": MODELS[model], "paint": paints[(k // 3) % len(paints)], "mark": rng.integers(0, 256, (2, 3))}
        sides = rng.integers(0, 8, 1 + k % 5)
        shots += [(f"car{k}", (45.0 * s + rng.uniform(-15, 15) + 180) % 360 - 180) for s in sides]
    order, n = [shots[i] for i in rng.permutation(len(shots))], 0
    while order:
        together = [order.pop()]
        if order and rng.random() < 0.3 and order[-1][0] != together[0][0]:
            together.append(order.pop())
        for m, (name, az) in enumerate(together):
            uid, v = f"img{n:04d}_{m}.jpg", looks[name]
            cv2.imwrite(str(root / uid), draw_photo(v, az, rng), [cv2.IMWRITE_JPEG_QUALITY, 95])
            truth[uid] = {"vehicle": name, "azimuth": az}
            make, model = v["model"] if rng.random() > wrong_model else names[rng.integers(len(names))]
            known = rng.random() > unknown
            lines.append({"uid": uid, "make": make if known else None, "model": model if known else None, "model_agreement": 1.0, "years": [2015, 2020] if known else None,
                          "colour": v["paint"], "body": None, "azimuth": float((round(az / 45) * 45 + 180) % 360 - 180), "marks": []})
        n += 1
    (work / "attributes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    return truth, looks


def person(screens, photos, truth, path, error=0.0, seed=0) -> int:
    """Answers one page like the html file does. Returns the number of pairs."""
    rng, rows = np.random.default_rng(seed), ["uid_a,uid_b,answer"]
    of = lambda i: truth[photos.crops[i].uid]["vehicle"]  # noqa: E731
    for s in screens:
        for i, j, _ in s["pairs"]:
            same = (of(i) == of(j)) != (rng.random() < error)
            rows.append(f'"{photos.crops[i].uid}","{photos.crops[j].uid}",{"same" if same else "different"}')
        rows += [f'"{photos.crops[s["anchor"][0]].uid}","{photos.crops[i].uid}",different' for i in s["anchor"][1:] if of(i) != of(s["anchor"][0])]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows) - 1
