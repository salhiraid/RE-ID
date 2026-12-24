"""Generated views for the train vehicles of a finished set, each checked before it is used.

    python -m internal_dataset synth --config <yaml>        # synth.generator = module:function or folder:<dir>

A generated view of photo A has the identity of A by construction, which gives a vehicle with a single photo its second view. But a generator invents what
the photo does not show. So only small turns are made, and a view stays only when
  1. the encoder ties it to its own vehicle, against ALL others of the set, as well as it does with real photos from another side,
  2. the paint did not change, and the view is not simply the photo again,
  3. with synth.check_views: the vision-language model of `describe` sees the wanted side and does not name another model.
How good the first check is depends on the encoder: the report says how many REAL photos are nearest to their own vehicle in the same test. When that
share is low, the check cannot see an invented detail, and a person must look (sheets/generated_*.jpg). To drop a wrong view, delete its image file.
Generated views are marked in crops.csv (synthetic = 1), never enter validation, and the trainer limits their share per vehicle
(data.internal.synthetic_max). A generator that fails the checks often is a bad generator for these images: the report says how often.
"""
from __future__ import annotations

import csv
import logging
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from . import attributes as A
from . import describe as D
from .groups import side_means, unit
from .views import sector

log = logging.getLogger("internal_dataset")


def load_generator(spec: str | None):
    if not spec:
        raise SystemExit("set synth.generator: module:function, or folder:<dir> with images made by another tool")
    if spec.startswith("folder:"):
        root = Path(spec[len("folder:"):])
        if not root.is_dir():
            raise SystemExit(f"synth.generator: no folder {root}")

        def from_folder(image, turn, azimuth, name):
            found = [p for e in ("png", "jpg", "jpeg") for s in (f"{turn:+d}", f"{turn:d}") if (p := root / name / f"{s}.{e}").is_file()]
            return cv2.imread(str(found[0]), cv2.IMREAD_COLOR) if found else None

        return from_folder
    from .build import load_encoder

    fn = load_encoder(spec)
    return lambda image, turn, azimuth, name: fn(image, turn, azimuth)


def cut_out(img: np.ndarray) -> np.ndarray:
    """The vehicle without the empty border of a render (one flat colour), like a detector box."""
    img = np.asarray(img, np.uint8)
    far = np.abs(img.astype(int) - np.median(np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]), axis=0)).max(2) > 12
    ys, xs = np.flatnonzero(far.mean(1) > 0.01), np.flatnonzero(far.mean(0) > 0.01)
    return img[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] if len(ys) > 16 and len(xs) > 16 else img


class Check:
    """Does a view show its vehicle? margin = similarity to the vehicle's photos from other sides, minus the similarity to the closest photo of any
    other vehicle, both without the mean of the side. floor: what the given percentile of the REAL photos reaches in the same test."""

    def __init__(self, x, rows, percentile: float):
        self.side = np.array([side_of(float(r["azimuth"]) if r["azimuth"] else None) for r in rows])
        self.pid, self.mean = np.array([r["pid"] for r in rows]), side_means(x, self.side)
        self.all = x.mean(0)
        self.z = np.stack([self._free(f, s) for f, s in zip(x, self.side)])
        real = [m for f, r, s in zip(x, rows, self.side) if s >= 0 and (m := self.margin(f, r["pid"], s)) is not None]
        self.n, self.first = len(real), float(np.mean(np.array(real) > 0)) if real else 0.0
        self.floor = float(np.percentile(real, percentile)) if real else np.inf

    def _free(self, f, side):
        return unit((f - self.mean.get(int(side), self.all))[None])[0]

    def margin(self, f, pid, side) -> float | None:
        sims, own = self.z @ self._free(f, side), self.pid == pid
        partners = own & ((self.side != side) | (side < 0))
        return float(sims[partners].max() - sims[~own].max()) if partners.any() and not own.all() else None


def same_picture(a, b, limit: float = 5.0) -> bool:
    """The generator gave the photo back: small copies differ by less than `limit` of 255 levels (untuned)."""
    a, b = (cv2.resize(i, (64, 64), interpolation=cv2.INTER_AREA).astype(float) for i in (a, b))
    return float(np.abs(a - b).max(2).mean()) < limit


def side_of(azimuth) -> int:
    return -1 if azimuth is None else int(round(azimuth / 45)) % 8


def synth(cfg: dict) -> dict:
    from .build import load_encoder

    root, s, make = Path(cfg["out_dir"]), cfg["synth"], load_generator(cfg["synth"]["generator"])
    if not (root / "crops.csv").is_file():
        raise SystemExit(f"{root} is not a finished set: run `build` first")
    with open(root / "crops.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if any(r.get("synthetic") == "1" for r in rows):
        raise SystemExit(f"{root} already has generated views; build a new set to try another generator")
    with open(root / "vehicles.csv", newline="", encoding="utf-8") as f:
        keep = {r["pid"] for r in csv.DictReader(f) if r["keep"].strip() != "0" and not r["merge_into"].strip()}
    encode = load_encoder(cfg["encoder"])

    def features(images):
        return unit(np.concatenate([np.asarray(encode(images[i:i + cfg["batch"]]), np.float32) for i in range(0, len(images), cfg["batch"])]))

    x = features([cv2.imread(str(root / r["file"])) for r in rows])
    pids = sorted({r["pid"] for r in rows})
    of = {p: [i for i, r in enumerate(rows) if r["pid"] == p] for p in pids}
    check = Check(x, rows, s["min_real_percentile"])
    if check.n < 30:
        raise SystemExit(f"only {check.n} real photos have a partner of the same vehicle from another side, 30 are needed to know how well a right view "
                         "must match: answer more pages of `ask`, or add annotated vehicles")

    if check.first < 0.5:
        log.warning("only %.0f %% of the real photos are nearest to their own vehicle: this encoder cannot see invented details, "
                    "look at sheets/generated_*.jpg", 100 * check.first)
    look, attributes = None, {}
    if s["check_views"]:
        look = D.Client(cfg["vlm"])
        attributes = D.read_attributes(Path(cfg["work"]) / "attributes.jsonl") if cfg.get("work") else {}
    why, new, shown = Counter(), [], []
    for p in pids:
        if p not in keep or rows[of[p][0]]["split"] != "train":
            continue
        sides, tries = {rows[i]["view"] for i in of[p]}, []
        for i in of[p]:
            az, name = float(rows[i]["azimuth"]) if rows[i]["azimuth"] else None, Path(rows[i]["file"]).stem
            img = cv2.imread(str(root / rows[i]["file"]))
            for turn in s["turns"]:
                to = None if az is None else (az + turn + 180) % 360 - 180
                if to is not None and sector(to) in sides:
                    continue  # a real photo shows this side already
                out = make(img, int(turn), az, name)
                if out is None:
                    why["not_generated"] += 1
                else:
                    tries.append((i, int(turn), to, img, cut_out(out)))
        if not tries:
            continue
        good = []
        for (i, turn, to, img, out), f in zip(tries, features([t[4] for t in tries])):
            margin = check.margin(f, p, side_of(to))
            colour = float(A.compatible(A.pixel_colour(img), A.pixel_colour(out))[0, 0])
            verdict = "paint_changed" if colour < cfg["groups"]["colour_min"] else "not_turned" if same_picture(cut_out(img), out) \
                else "not_its_vehicle" if margin is None or margin < check.floor else ""
            if look and not verdict:
                seen = look.describe(out)
                off = None if to is None or seen["azimuth"] is None else abs((seen["azimuth"] - to + 180) % 360 - 180)
                verdict = "another_model" if D.same_model(seen, attributes.get(rows[i]["uid"], {})) is False else "wrong_side" if off is None or off > 30 else ""
            if verdict:
                why[verdict] += 1
            else:
                good.append((margin, i, turn, to, out))
            shown.append((p, img, out, verdict or "ok", turn))
        used: set = set()
        for _, i, turn, to, out in sorted(good, key=lambda g: -g[0]):
            view = sector(to)
            if len(used) < s["per_vehicle"] and (view == "unknown" or view not in used):
                used.add(view if view != "unknown" else (i, turn))
                file = f"images/{Path(rows[i]['file']).stem}_gen{turn:+d}.jpg"
                cv2.imwrite(str(root / file), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
                new.append({**rows[i], "file": file, "view": view, "azimuth": "" if to is None else round(to, 1), "box_w": out.shape[1], "box_h": out.shape[0],
                            "synthetic": 1, "uid": f"{rows[i]['uid']}#gen{turn:+d}"})
            else:
                why["not_needed"] += 1
    if new:
        shutil.copy(root / "crops.csv", root / "crops.real.csv")
        with open(root / "crops.tmp", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, [*rows[0], *(["synthetic"] if "synthetic" not in rows[0] else [])], restval=0)
            w.writeheader()
            w.writerows(rows + new)
        (root / "crops.tmp").replace(root / "crops.csv")
    n = _sheets(root, shown)
    judged = len(shown)
    return {"generated": judged, "kept": len(new), "vehicles_with_new_views": len({r["pid"] for r in new}), "dropped": dict(why),
            "passed_the_checks": round(sum(v == "ok" for *_, v, _ in shown) / judged, 3) if judged else None, "real_photos_in_the_same_test": check.n,
            "real_photos_nearest_to_their_own_vehicle": round(check.first, 3), "sheets": n}


def _sheets(root: Path, shown: list, per_page: int = 24) -> int:
    """sheets/generated_<n>.jpg: real photo | generated view | verdict."""
    from .sheets import CELL, _fit, _put

    pages = [shown[i:i + per_page] for i in range(0, len(shown), per_page)]
    (root / "sheets").mkdir(exist_ok=True)
    for n, page in enumerate(pages, 1):
        cells = []
        for pid, img, out, verdict, turn in page:
            c = np.full((CELL + 16, 2 * CELL + 12, 3), 255, np.uint8)
            c[:CELL, :CELL], c[:CELL, CELL:2 * CELL] = _fit(img), _fit(out)
            _put(c, f"pid {pid} {turn:+d}: {verdict.replace('_', ' ')}", 2, CELL + 11, 0.34, (30, 120, 30) if verdict == "ok" else (40, 40, 190))
            cells.append(c)
        cells += [np.full_like(cells[0], 255)] * (-len(cells) % 4)
        sheet = np.concatenate([np.concatenate(cells[i:i + 4], 1) for i in range(0, len(cells), 4)])
        cv2.imwrite(str(root / "sheets" / f"generated_{n:03d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return len(pages)
