"""Build the internal training set: with annotation, from tracks without annotation, or from loose photos. See docs/INTERNAL_DATASET.md and
docs/IMAGE_DATASET.md for the design and the commands.

    build(cfg)      crops -> vehicles -> a few different views each -> colour / type / look-alike groups -> small balanced selection -> files
    describe(cfg)   make, model, years, colour, side of every image from a vision-language model on your machine (describe.py)
    ask(cfg)        loose photos: a page with questions for a person; the answers make the identities (ask.py, link.py)
    calibrate(cfg)  on ANNOTATED crops: the thresholds and the view estimator that the image-only mode needs, with their measured quality

Output of build, in out_dir (outside git): images/*.jpg (no padding), crops.csv, vehicles.csv (the file a person corrects: columns keep,
merge_into, gid, colour), sheets/*.jpg to review it, summary.json, build_config.yaml. read.read_dataset() applies the corrections when loading.
"""
from __future__ import annotations

import csv
import hashlib
import importlib
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from dataset_generator.pipeline import check_out_dir

from . import ask as Q
from . import attributes as A
from . import describe as D
from . import groups as G
from . import link as L
from . import views as V
from .sheets import write_sheets
from .sources import load_folder, load_kit, read_crop

log = logging.getLogger("internal_dataset")
CROP_FIELDS = ["file", "split", "pid", "video", "frame", "time_s", "view", "azimuth", "dist_m", "box_w", "box_h", "occluded", "synthetic", "uid"]
VEHICLE_FIELDS = ["pid", "keep", "merge_into", "gid", "name", "make", "model", "years", "model_agreement", "colour", "colour_conf", "type", "type_conf", "rel_size",
                  "split", "video", "site", "vehicle", "label_source", "n_crops", "n_views", "azimuth_span", "lookalikes_in_video", "note"]


# ---- helpers ------------------------------------------------------------------------------------------------------------

def load_encoder(spec: str):
    module, _, name = spec.partition(":")
    if not name:
        raise SystemExit(f"encoder must be module:function, got {spec!r}")
    return getattr(importlib.import_module(module), name)


def load_source(cfg: dict) -> list:
    s = cfg["source"]
    if s["type"] == "kit":
        crops = load_kit(s["root"])
    elif s["type"] == "folder":
        crops = load_folder(s["root"], s.get("pattern"), s.get("fps"))
    else:
        raise SystemExit(f"source.type must be kit or folder, got {s['type']!r}")
    banned = {str(v) for v in cfg.get("exclude_videos") or []}
    for path in cfg.get("exclude_splits") or []:
        split = json.loads(Path(path).read_text(encoding="utf-8"))
        banned |= set(split["validation"]) | set(split["test"])
    if not banned:
        log.warning("no exclude_splits / exclude_videos: make sure that no video of the tracking evaluation is in this source")
    kept = [c for c in crops if c.video not in banned]
    if not kept:
        raise SystemExit(f"all {len({c.video for c in crops})} videos of the source are evaluation videos, nothing is left to train on. full_eval puts "
                         "every video in validation or test: keep some out with full_eval --holdout-videos (docs/INTERNAL_DATASET.md, section 5)")
    log.info("%d crops, %d of them in evaluation videos (dropped)", len(crops), len(crops) - len(kept))
    return kept


def thin(crops, n: int) -> list:
    """At most n crops, evenly spaced in time."""
    cs = sorted(crops, key=lambda c: (c.frame or 0, c.uid))
    return cs if len(cs) <= n else [cs[i] for i in np.linspace(0, len(cs) - 1, n).round().astype(int)]


def embed(crops, encode, batch: int) -> None:
    """Fill Crop.feat of the crops that have none."""
    todo = [c for c in crops if c.feat is None]
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        for c, f in zip(part, G.unit(np.asarray(encode([read_crop(c) for c in part]), np.float32))):
            c.feat = f


def mean_feats(nodes) -> np.ndarray:
    return G.unit(np.stack([np.mean([c.feat for c in cs], axis=0) for cs in nodes]))


def halves(nodes):
    """(parts, node index per part): the first and the second half in time of every node with at least 4 crops."""
    parts, owner = [], []
    for i, cs in enumerate(nodes):
        if len(cs) >= 4:
            cs = sorted(cs, key=lambda c: (c.frame or 0, c.uid))
            parts += [cs[:len(cs) // 2], cs[len(cs) // 2:]]
            owner += [i, i]
    return parts, owner


def by_key(crops, key) -> dict:
    out = defaultdict(list)
    for c in crops:
        out[key(c)].append(c)
    return dict(out)


# ---- image-only mode: which crops are one vehicle -------------------------------------------------------------------------

def pseudo_vehicles(crops, cfg: dict, encode, cal: dict) -> dict:
    """{name: crops} of ONE video without any annotation: tracks are cut where a swap is possible, then where the look changes, and the pieces
    of one vehicle are joined. Without track information every image starts as its own node."""
    v, batch, t = cfg["views"], cfg["batch"], cfg["tracks"]
    nodes, singles = [], [[c] for c in crops if c.track is None]
    for part in G.safe_parts([c for c in crops if c.track is not None], t["touch_overlap"], t["gap_steps"]):
        if len(part) < v["min_crops"]:
            continue
        few = thin(part, v["candidates"])
        embed(few, encode, batch)
        at = [0, *(part.index(few[i]) for i in G.split_points([c.feat for c in few], cal["split_cos"])[1:]), len(part)]
        nodes += [part[a:b] for a, b in zip(at, at[1:])]
    embed([c for (c,) in singles], encode, batch)
    cos = max([cal["identity_cos_tracks"]] * bool(nodes) + [cal["identity_cos_crops"]] * bool(singles), default=1.0)
    nodes += singles
    if not nodes:
        return {}
    out = defaultdict(list)
    for lab, cs in zip(G.cluster(mean_feats([[c for c in cs if c.feat is not None] for cs in nodes]), cos, G.same_frame(nodes)), nodes):
        out[f"{crops[0].video}#p{lab}"] += cs
    return dict(out)


def certain_only(vehicles: dict, picked: dict, gid: dict) -> set:
    """Image-only mode: two look-alikes of one video may be ONE vehicle that was found twice. Training them as different would be the worst
    possible label noise, so of each (video, group) only vehicles that were seen together in a frame are kept. Returns the names to keep."""
    frames, keep = {n: {(c.video, c.frame) for c in vehicles[n] if c.frame is not None} for n in picked}, set()
    for team in by_key(picked, lambda n: (picked[n][0].video, gid[n])).values():
        sure: list = []
        for n in sorted(team, key=lambda n: (-len(picked[n]), n)):
            if all(frames[n] & frames[m] for m in sure):
                sure.append(n)
        keep |= set(sure)
    return keep


# ---- loose photos -------------------------------------------------------------------------------------------------------

def work_dir(cfg: dict) -> Path:
    if not cfg.get("work"):
        raise SystemExit("set `work` in the config: a folder outside git for the descriptions, the pages and the answers")
    check_out_dir(Path(cfg["work"]).resolve())
    return Path(cfg["work"])


def load_photos(cfg: dict) -> tuple[L.Photos, dict]:
    """The photos with their features (kept in <work>/features.npz) and descriptions. Files that are exact copies of another are left out."""
    work, seen, crops = work_dir(cfg), set(), []
    for c in load_source(cfg):
        key = hashlib.md5(c.path.read_bytes()).digest()
        if key not in seen and min(read_crop(c).shape[:2]) >= cfg["views"]["min_side_px"]:
            seen.add(key)
            crops.append(c)
    if len(crops) < 2:
        raise SystemExit(f"only {len(crops)} different photos of at least {cfg['views']['min_side_px']} px")
    store = work / "features.npz"
    if store.is_file():
        d = np.load(store)
        if str(d["encoder"]) == cfg["encoder"]:
            known = dict(zip(d["uid"].tolist(), d["feat"]))
            for c in crops:
                c.feat = known.get(c.uid)
    if any(c.feat is None for c in crops):
        embed(crops, load_encoder(cfg["encoder"]), cfg["batch"])
        work.mkdir(parents=True, exist_ok=True)
        np.savez(store, encoder=cfg["encoder"], uid=np.array([c.uid for c in crops]), feat=np.stack([c.feat for c in crops]))
    attributes = D.read_attributes(work / "attributes.jsonl")
    if not any(c.uid in attributes for c in crops):
        log.warning("no descriptions in %s: run `describe` first, else model, years and visible side are unknown and many more questions are needed", work)
    attributes = L.drop_wrong_models(L.read_answers(work / "answers")[1], attributes)
    return L.Photos(crops, attributes, cfg["photos"]["neighbours"]), attributes


def describe_images(cfg: dict) -> dict:
    """All loose photos; of a video 3 crops per vehicle (or track) are enough for its make and model."""
    crops = load_source(cfg)
    linked = by_key([c for c in crops if c.vehicle or c.track], lambda c: (c.video, c.vehicle or c.track))
    crops = [c for c in crops if not (c.vehicle or c.track)]
    for cs in linked.values():
        big = sorted(cs, key=lambda c: (bool(c.occluded), -min(c.size) if c.size else 0))[: max(3, len(cs) // 2)]
        crops += thin(big, 3)
    return D.run(crops, read_crop, cfg["vlm"], work_dir(cfg) / "attributes.jsonl")


def ask(cfg: dict) -> dict:
    photos, attributes = load_photos(cfg)
    return Q.ask(photos, attributes, work_dir(cfg), cfg, read_crop)[0]


def split_unproven(names, gid: dict, different) -> dict:
    """{name: "set0" | "set1" | ...}. Look-alikes that nobody told apart may be one car: they get different sets, and only vehicles of one set are ever
    compared as different vehicles (batches and metrics work inside one `video`, here one set)."""
    out = {}
    for team in by_key(names, lambda n: gid[n]).values():
        sets: list = []
        for n in team:
            home = next((s for s in sets if all(different(n, m) for m in s)), None)
            if home is None:
                sets.append(home := [])
            home.append(n)
        for k, s in enumerate(sorted(sets, key=len, reverse=True)):
            out.update({n: f"set{k}" for n in s})
    return out


def estimate_azimuths(crops, view_probe) -> int:
    """Azimuth from the encoder feature for crops without a road position (weights from calibrate). Returns how many were filled."""
    todo = [c for c in crops if c.azimuth is None and c.feat is not None]
    if todo and view_probe is not None:
        s = np.c_[np.stack([c.feat for c in todo]), np.ones(len(todo))] @ view_probe
        for c, (cos, sin) in zip(todo, s):
            if np.hypot(cos, sin) > 0.4:  # a short vector means the estimator does not know
                c.azimuth = float(np.degrees(np.arctan2(sin, cos)))
                c.view = V.sector(c.azimuth)
    return sum(c.azimuth is not None for c in todo)


def load_calibration(path) -> dict:
    d = np.load(path, allow_pickle=False)
    return {k: (d[k] if d[k].ndim else float(d[k])) for k in d.files if k != "report"}


# ---- the build -----------------------------------------------------------------------------------------------------------

def describe(vehicles: dict, probe, attrs: dict) -> dict:
    """{name: {colour (8,), type (9,) or None, size, attr}} from the chosen views of every vehicle; attrs: {name: voted description} or {}."""
    sizes, out = A.relative_sizes([c for cs in vehicles.values() for c in cs]), {}
    mono = {v: A.is_monochrome([read_crop(c) for c in random.Random(0).sample(cs, min(30, len(cs)))])
            for v, cs in by_key([c for cs in vehicles.values() for c in cs], lambda c: c.video).items()}
    for name, cs in vehicles.items():
        uniform = np.full(len(A.COLOURS), 1 / len(A.COLOURS))
        if mono[cs[0].video]:
            colour = uniform
        else:
            clear = [c for c in cs if not c.occluded] or cs
            colour = A.combine([A.pixel_colour(read_crop(c)) for c in clear])
        kind = None
        if probe is not None:
            x = np.stack([c.feat for c in cs])
            kind = A.predict_linear(probe["type"], x).mean(0)
            if not mono[cs[0].video]:
                colour = colour * A.predict_linear(probe["colour"], x).mean(0)
                colour /= colour.sum()
        size, attr = [sizes[c.uid] for c in cs if c.uid in sizes], attrs.get(name, {})
        if attr.get("colour"):
            colour = L.colour_of(attr, colour)
        out[name] = {"colour": colour, "type": kind, "size": float(np.median(size)) if size else None, "attr": attr}
    return out


def lookalike_groups(vehicles: dict, info: dict, g: dict, cos: float) -> dict:
    """{name: group number}: vehicles that the encoder cannot tell apart and whose colour, size and model do not contradict each other, plus the
    vehicles with the same known model, years and colour."""
    names = list(vehicles)
    colour = np.stack([info[n]["colour"] for n in names])

    def allowed(i, j):
        a, b = info[names[i]]["size"], info[names[j]]["size"]
        return (A.compatible(colour[i], colour[j])[0, 0] >= g["colour_min"] and (a is None or b is None or max(a, b) / min(a, b) <= g["size_ratio_max"])
                and D.same_model(info[names[i]]["attr"], info[names[j]]["attr"]) is not False)

    attr = [info[n]["attr"] for n in names]
    model = [D.model_key(a) for a in attr]
    label = [int(v) for v in G.cluster(mean_feats(list(vehicles.values())), cos, None, allowed, tag=model)]
    twins = by_key([i for i, m in enumerate(model) if m], lambda i: (model[i], int(colour[i].argmax())))
    links = [(label[i], label[j]) for ix in twins.values() for a, i in enumerate(ix) for j in ix[a + 1:] if D.same_model(attr[i], attr[j])]
    return dict(zip(names, _merge(label, links)))


def _merge(label: list, links) -> list:
    """Labels after joining the linked ones."""
    parent = {v: v for v in label}

    def find(v):
        while parent[v] != v:
            v = parent[v]
        return v

    for a, b in links:
        parent[find(a)] = find(b)
    return [find(v) for v in label]


def model_places(info: dict, gid: dict) -> dict:
    """{name: number}: vehicles of one model (or one look-alike group) belong together, so that validation has only models that training never saw.
    Published models lose up to 30 % mAP on unseen vehicle types (docs/IMAGE_DATASET.md): a split that hides this looks better than it is."""
    names = list(gid)
    label, first = [gid[n] for n in names], {}
    links = []
    for n in names:
        if key := D.model_key(info[n]["attr"]):
            links.append((gid[n], first.setdefault(key, gid[n])))
    place = _merge(label, links)
    named = {p for n, p in zip(names, place) if D.model_key(info[n]["attr"])}
    if named:
        place = [p if p in named else -1 for p in place]  # a vehicle of unknown model may be a model of the other split: it can only train
    return dict(zip(names, place))


def choose(vehicles: dict, info: dict, gid: dict, s: dict, per_vehicle: int, place: dict | None = None) -> dict:
    """{name: split}. Whole videos (whole sites when known; `place` for loose photos) go to train or val. Inside a split the picks go round the
    (video, colour) cells, best vehicle first, and a picked vehicle brings its look-alikes of the same video along: those pairs are what a swap confuses."""
    video = {n: cs[0].video for n, cs in vehicles.items()}
    photos, max_per_video = place is not None, s["max_per_video"] if place is None else len(vehicles)
    place = place or {n: cs[0].site or cs[0].video for n, cs in vehicles.items()}
    rng, count = random.Random(s["seed"]), Counter(place.values())
    places = sorted(p for p in count if p != -1)
    rng.shuffle(places)
    val, n_val, small = set(), 0, [p for p in places if count[p] <= 1.5 * s["val_frac"] * len(vehicles)]
    if photos:  # a common model alone can be half of the photos
        places = [*small, *sorted(set(places) - set(small), key=lambda p: count[p])]
    for p in places if -1 in count else places[:-1]:  # something always stays in train
        if n_val >= s["val_frac"] * len(vehicles):
            break
        if photos and val and n_val + count[p] > 1.5 * s["val_frac"] * len(vehicles):
            continue
        val.add(p)
        n_val += count[p]
    if not val and s["val_frac"] > 0:
        log.warning("only one video / site / model: no validation split, train with VeRi validation or add data")
    mates = by_key(vehicles, lambda n: (video[n], gid[n]))

    def score(n):
        cs = vehicles[n]
        wide = [max(c.size) for c in cs if c.size]
        return (V.azimuth_span(cs) / 90 + 0.5 * np.log2(max(wide) / min(wide)) if wide else 0) + len(cs) / per_vehicle + (len(mates[(video[n], gid[n])]) > 1)

    value, out = {n: float(score(n)) for n in vehicles}, {}
    for split, limit in (("val", round(s["max_vehicles"] * s["val_frac"]) if val else 0), ("train", s["max_vehicles"])):
        limit -= sum(v == "val" for v in out.values()) if split == "train" else 0
        names = [n for n in vehicles if (place[n] in val) == (split == "val")]
        cells = by_key(sorted(names, key=lambda n: (-value[n], n)), lambda n: (video[n], int(info[n]["colour"].argmax())))
        order, used, taken = sorted(cells), Counter(), 0
        rng.shuffle(order)
        while taken < limit and any(cells.values()):
            for cell in order:
                while cells[cell] and cells[cell][0] in out:
                    cells[cell].pop(0)
                if not cells[cell] or taken >= limit:
                    continue
                first = cells[cell].pop(0)
                team = sorted(mates[(video[first], gid[first])], key=lambda n: (n != first, -value[n], n))[:4]
                for n in team:
                    if n not in out and taken < limit and used[video[n]] < max_per_video:
                        out[n] = split
                        used[video[n]] += 1
                        taken += 1
    return out


def build(cfg: dict) -> dict:
    out = Path(cfg["out_dir"]).resolve()
    check_out_dir(out)
    if out.is_dir() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; choose a new out_dir (vehicles.csv may hold corrections made by hand)")
    if cfg["labels"] not in ("annotation", "images", "photos"):
        raise SystemExit(f"labels must be annotation, images or photos, got {cfg['labels']!r}")
    v, encode, joined = cfg["views"], load_encoder(cfg["encoder"]), None
    if cfg["labels"] == "photos":
        photos, attributes = load_photos(cfg)
        crops = photos.crops
    else:
        crops, attributes = load_source(cfg), D.read_attributes(Path(cfg["work"]) / "attributes.jsonl") if cfg.get("work") else {}
    truth = {c.uid: c.vehicle for c in crops if c.vehicle is not None}
    cal = load_calibration(cfg["calibration"]) if cfg.get("calibration") else None
    probe = dict(np.load(cfg["probe"])) if cfg.get("probe") else None

    if cfg["labels"] == "annotation":
        labelled = [c for c in crops if c.vehicle is not None]
        if not labelled:
            raise SystemExit("no crop has an annotated vehicle; use labels: images")
        V.set_azimuths(labelled, v["heading_window_s"], v["min_speed_mps"])
        V.described_azimuths(labelled, attributes)
        vehicles = by_key(labelled, lambda c: c.vehicle)
        if cfg["source"]["type"] == "folder" and all(c.frame is None and c.track is None and c.video == "unknown" for c in labelled):
            log.warning("nothing but the vehicle is known about these images: use labels: photos. With labels: annotation all are one video, so there is no "
                        "validation, and two photos of one side count as copies")
    elif cfg["labels"] == "photos":
        answers = L.read_answers(work_dir(cfg) / "answers")[0]
        joined = L.Vehicles(photos, answers, cfg["groups"]["target_precision"])
        vehicles = {str(a): [crops[i] for i in sorted(m)] for a, m in joined.members.items() if a not in joined.conflicts}
    else:
        if cal is None:
            raise SystemExit("labels: images needs `calibration`: run `python -m internal_dataset calibrate` on annotated videos first, so that the "
                             "similarity thresholds are measured and not guessed")
        for c in crops:
            c.vehicle = None  # an existing annotation is only used to measure the result
        V.set_azimuths(crops, v["heading_window_s"], v["min_speed_mps"])
        vehicles = {}

    picked = {}

    def pick(some: dict) -> None:
        for name, cs in some.items():
            cs = thin([c for c in cs if c.size is None or min(c.size) >= v["min_side_px"]], 60)
            if cfg["labels"] == "images":
                embed(thin(cs, v["candidates"]), encode, cfg["batch"])
                cs = [c for c in cs if c.feat is not None]
                estimate_azimuths(cs, cal.get("view_probe"))
            few = V.select_views(cs, v["per_vehicle"], v["min_dist"] if joined is None else cfg["photos"]["min_dist"], v["max_occluded"])
            if len(few) >= least:
                picked[name] = few

    least = v["min_crops"] if joined is None else cfg["photos"]["min_images"]
    if cfg["labels"] in ("annotation", "photos"):
        pick(vehicles)
    else:
        for _, cs in sorted(by_key(crops, lambda c: c.video).items()):  # one video at a time: a vehicle is only followed inside a video
            found = pseudo_vehicles(cs, cfg, encode, cal)
            pick(found)
            vehicles.update(found)
            keep = {id(c) for few in picked.values() for c in few}
            for c in cs:
                if id(c) not in keep:
                    c.feat = None  # 2048 numbers per image: only the chosen ones stay in memory
        log.info("image-only labels: %d crops -> %d vehicles", len(crops), len(vehicles))
    n_all = len(vehicles)
    if len(picked) < 2:
        raise SystemExit(f"only {len(picked)} of {n_all} vehicles have {least} different views; "
                         + ("lower views.min_crops / views.min_dist" if joined is None else "answer more pages (`ask`), or set photos.min_images: 1"))
    log.info("%d vehicles, %d with at least %d different views", n_all, len(picked), least)
    embed([c for cs in picked.values() for c in cs], encode, cfg["batch"])

    attrs = {}
    for n in picked:
        known = [attributes[c.uid] for c in vehicles[n] if c.uid in attributes]
        no = {a["not_model"] for a in known if a.get("not_model")}
        known = [{**a, "make": None, "model": None, "years": None} if (D.model_key(a) or (a.get("make"), None)) in no else a for a in known]
        if known:
            attrs[n] = D.vote(known, cfg["vlm"]["min_agreement"])
    if joined is not None:
        for c in crops:
            c.video, c.frame = "photos", None
    info, g = describe(picked, probe, attrs), cfg["groups"]
    cos = g["lookalike_cos"]
    if cos is None:
        if joined is None:
            parts, owner = halves(list(picked.values()))
        else:
            parts, owner = [[c] for cs in picked.values() for c in cs], [n for n, cs in picked.items() for _ in cs]
        if joined is not None and max(len(cs) for cs in picked.values()) < 2:
            cos = 1.0  # no vehicle has two photos: only the names group them
        else:
            cos = cal["lookalike_cos"] if cal else G.lookalike_threshold(mean_feats(parts), owner)
    gid = lookalike_groups(picked, info, g, cos)
    summary = {"labels": cfg["labels"], "encoder": cfg["encoder"], "lookalike_cos": round(float(cos), 4), "vehicles_found": n_all,
               "vehicles_with_enough_views": len(picked)}
    if cfg["labels"] == "images":
        keep = certain_only(vehicles, picked, gid)
        summary["dropped_maybe_same_as_another"] = len(picked) - len(keep)
        picked = {n: cs for n, cs in picked.items() if n in keep}
    place = None
    if joined is not None:
        place = model_places(info, gid) if cfg["photos"]["unseen_models"] else gid
        order = sorted(picked, key=lambda n: (-len(picked[n]), n))
        home = split_unproven(order, gid, lambda n, m: joined.different(int(n), int(m)))
        for n, cs in picked.items():
            for c in cs:
                c.video = home[n]
        summary.update(contradicting_vehicles=len(joined.conflicts), joined_without_a_person=joined.joined_alone,
                       lookalikes_nobody_told_apart=sum(h != "set0" for h in home.values()), with_model=sum(bool(a.get("model")) for a in attrs.values()))
    split = choose(picked, info, gid, cfg["select"], v["per_vehicle"], place)
    if cfg["labels"] == "images" and truth:
        rows = [(name, truth.get(c.uid)) for name, cs in vehicles.items() for c in cs]
        ids = {n: i for i, n in enumerate(vehicles)}
        summary["checked_against_annotation"] = G.pair_scores([ids[n] for n, _ in rows], [t for _, t in rows])
    summary.update(export(out, picked, info, gid, split, cfg))
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out / "build_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return summary


def _r(x, n=2):
    return "" if x is None else round(float(x), n)


def export(out: Path, vehicles: dict, info: dict, gid: dict, split: dict, cfg: dict) -> dict:
    (out / "images").mkdir(parents=True)
    video = {n: vehicles[n][0].video for n in split}
    names = sorted(split, key=lambda n: (split[n], gid[n], video[n], n))
    team = Counter((video[n], gid[n]) for n in names)
    crop_rows, vehicle_rows = [], []
    for pid, n in enumerate(names, 1):
        cs, i = vehicles[n], info[n]
        for k, c in enumerate(cs):
            file = f"images/{pid:05d}_{k:02d}_{c.view}.jpg"
            if not cv2.imwrite(str(out / file), read_crop(c), [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise RuntimeError(f"cannot write {out / file}")
            crop_rows.append(dict(zip(CROP_FIELDS, (file, split[n], pid, c.video, "" if c.frame is None else c.frame, _r(c.time_s, 3), c.view, _r(c.azimuth, 1),
                                                    _r(c.dist), _r(c.size[0], 1), _r(c.size[1], 1), "" if c.occluded is None else int(c.occluded), 0, c.uid))))
        known, a = i["colour"].max() >= 0.4, i["attr"]
        shown = {**a, "colour": A.COLOURS[i["colour"].argmax()] if known else None}
        vehicle_rows.append(dict(zip(VEHICLE_FIELDS, (
            pid, 1, "", gid[n], f"{D.label(shown)}_{pid:04d}", a.get("make") or "", a.get("model") or "", D.years_text(a),
            _r(a["model_agreement"]) if a.get("model") else "", A.COLOURS[i["colour"].argmax()] if known else "unknown", _r(i["colour"].max()),
            "" if i["type"] is None else A.VERI_TYPES[i["type"].argmax()], "" if i["type"] is None else _r(i["type"].max()), _r(i["size"]),
            split[n], video[n], cs[0].site or "", n, cfg["labels"], len(cs), len({c.view for c in cs} - {"unknown"}), _r(V.azimuth_span(cs), 0),
            team[(video[n], gid[n])] - 1, ""))))
    for file, fields, rows in (("crops.csv", CROP_FIELDS, crop_rows), ("vehicles.csv", VEHICLE_FIELDS, vehicle_rows)):
        with open(out / file, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows(rows)
    n_sheets = write_sheets(out, vehicle_rows, crop_rows) if cfg["sheets"] else 0
    tr = [r for r in vehicle_rows if r["split"] == "train"]
    return {"vehicles": len(names), "crops": len(crop_rows), "train_vehicles": len(tr), "val_vehicles": len(names) - len(tr),
            "videos": len(set(video.values())), "with_lookalike_in_video": sum(r["lookalikes_in_video"] > 0 for r in vehicle_rows),
            "models": dict(Counter(f"{r['make']} {r['model']}" for r in vehicle_rows if r["model"]).most_common(15)),
            "colours": dict(Counter(r["colour"] for r in vehicle_rows)), "views": dict(Counter(r["view"] for r in crop_rows)),
            "median_azimuth_span": float(np.median([r["azimuth_span"] for r in vehicle_rows])), "sheets": n_sheets}


# ---- calibration on annotated crops ------------------------------------------------------------------------------------

def calibrate(cfg: dict, out: Path) -> dict:
    """Measure on annotated videos what the image-only mode will do, and store the thresholds that reach groups.target_precision."""
    v, target = cfg["views"], cfg["groups"]["target_precision"]
    crops = [c for c in load_source(cfg) if c.vehicle is not None]
    if not crops:
        raise SystemExit("calibrate needs annotated crops")
    V.set_azimuths(crops, v["heading_window_s"], v["min_speed_mps"])
    full = {n: cs for n, cs in by_key(crops, lambda c: c.vehicle).items() if len(cs) >= 4}
    nodes = [thin(cs, v["candidates"]) for cs in full.values()]
    used = [c for cs in nodes for c in cs]
    embed(used, load_encoder(cfg["encoder"]), cfg["batch"])

    parts, owner = halves(nodes)
    x_all, owner_all = mean_feats(parts), owner
    some = [i for i, o in enumerate(owner) if o % 2 == 0 or i % 2 == 0]  # a tracker that lost every second vehicle: the others have no partner
    parts, owner, x = [parts[i] for i in some], [owner[i] for i in some], x_all[some]
    tracks_cos, curve = G.calibrate(x, owner, G.same_frame(parts), target, [p[0].video for p in parts])
    single = [c for i, cs in enumerate(nodes) for c in thin(cs, 1 + i % 8)]  # 1 to 8 images per vehicle
    crops_cos, crop_curve = G.calibrate(np.stack([c.feat for c in single]), [c.vehicle for c in single], G.same_frame([[c] for c in single]), target,
                                        [c.video for c in single])
    worst = []  # the least similar cut of tracks that hold one vehicle: below this a cut is a real change of vehicle in 98 % of the cases
    for cs in nodes:
        f = G.unit([c.feat for c in cs])
        cuts = range(3, len(cs) - 2)
        worst += [min(float(G.unit(f[:i].sum(0)) @ G.unit(f[i:].sum(0))) for i in cuts)] if len(cs) >= 6 else []
    result = {"identity_cos_tracks": tracks_cos, "identity_cos_crops": crops_cos, "split_cos": float(np.percentile(worst, 2)) if worst else -1.0,
              "lookalike_cos": G.lookalike_threshold(x_all, owner_all)}
    report = {**{k: round(v_, 4) for k, v_ in result.items()}, "vehicles": len(nodes), "crops": len(used), "tracks_curve": curve, "crops_curve": crop_curve}

    known = [c for c in used if c.azimuth is not None]
    places = sorted({c.video for c in known})
    key = (lambda c: c.video) if len(places) > 1 else (lambda c: c.vehicle)
    ids = sorted({key(c) for c in known})
    if len(known) >= 200 and len(ids) > 1:
        test_ids = set(random.Random(0).sample(ids, max(1, len(ids) // 5)))
        f = np.c_[np.stack([c.feat for c in known]), np.ones(len(known))].astype(np.float64)
        a = np.radians([c.azimuth for c in known])
        y, test = np.c_[np.cos(a), np.sin(a)], np.array([key(c) in test_ids for c in known])
        ridge = lambda m: np.linalg.solve(f[m].T @ f[m] / m.sum() + 1e-4 * np.eye(f.shape[1]), f[m].T @ y[m] / m.sum())  # noqa: E731
        p = f[test] @ ridge(~test)
        err = np.abs((np.degrees(np.arctan2(p[:, 1], p[:, 0]) - a[test]) + 180) % 360 - 180)
        report["view_median_error_deg"], report["view_error_below_45deg"] = round(float(np.median(err)), 1), round(float((err < 45).mean()), 3)
        result["view_probe"] = ridge(np.ones(len(f), bool))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **result, report=json.dumps(report))
    return report
