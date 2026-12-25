"""Pages on which a person says which photos show the same vehicle. A page is one html file: it opens in any browser, works offline, sends nothing.

    python -m internal_dataset ask --config <yaml>      # writes <work>/pages/page_001.html and prints what is known so far
    # answer the page, press "Save answers", put page_001.csv into <work>/answers/, run `ask` again: the next page asks what is still unsure

One screen = one vehicle on the left and up to 8 candidates; click the ones that are the same vehicle. One screen gives 8 answers in a few seconds.
The questions are the most promising pairs. Photos that belong together are asked as one vehicle. Every "same" is shown a second time on a later page,
because one wrong "same" mixes two vehicles; a few old questions come back as well, to measure how reliable the answers are. Best is another person.
"""
from __future__ import annotations

import base64
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from . import describe as D
from .link import Photos, Vehicles, model_check, quality, read_answers

THUMB = 420


def _thumb(img) -> str:
    s = min(1.0, THUMB / max(img.shape[:2])) if max(img.shape[:2]) > THUMB else min(2.0, THUMB / max(img.shape[:2]))
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()).decode()


def open_pairs(v: Vehicles, votes: dict) -> dict:
    """{(vehicle, vehicle): (chance that they are one, photo i, photo j)} for every pair of vehicles that nobody decided yet, with its most likely photos."""
    f, out = v.photos, {}
    asked = {tuple(sorted((f.index[a], f.index[b]))) for a, b in votes if a in f.index and b in f.index}
    for (i, j), p in zip(f.pairs.tolist(), v.p.tolist()):
        a, b = v.label[i], v.label[j]
        if a == b or v.different(a, b) or (i, j) in asked or a in v.conflicts or b in v.conflicts:
            continue
        if a > b:
            a, b, i, j = b, a, j, i
        if (a, b) not in out or p > out[(a, b)][0]:
            out[(a, b)] = (p, i, j)
    return out


def make_screens(v: Vehicles, votes: dict, n: int, candidates: int, repeat: float, seed: int) -> list[dict]:
    """[{"anchor": [photo, ...], "pairs": [(photo of the anchor, photo, more photos of that vehicle), ...]}]. First the pairs that need another look, then
    for the vehicles with the most to gain their most likely partners, at last a few old questions to measure the person."""
    f, rng, near, used, screens = v.photos, np.random.default_rng([seed, len(votes)]), defaultdict(list), set(), []
    again = defaultdict(set)
    for i, j in v.again:
        again[i].add(j)
        again[j].add(i)
    while again and len(screens) < n:
        i = max(again, key=lambda k: (len(again[k]), -k))
        js = sorted(again[i])[:candidates]
        screens.append({"anchor": [i], "pairs": [(i, j, []) for j in js]})  # only the two photos in question: the rest of the vehicle may be wrong
        for j in js:
            again[i].discard(j)
            again[j].discard(i)
        again = defaultdict(set, {k: s for k, s in again.items() if s})
    for (a, b), (p, i, j) in open_pairs(v, votes).items():
        near[a].append((p, b, i, j))
        near[b].append((p, a, j, i))
    for a in near:
        near[a].sort(key=lambda q: (-q[0], q[1]))
    noise = {a: rng.random() for a in near}
    gain = lambda a: noise[a] if not votes else sum(q[0] for q in near[a][:candidates])  # noqa: E731  first page: any vehicle, to learn what is similar
    for a in sorted(near, key=lambda a: (-gain(a), noise[a])):
        if len(screens) >= n:
            break
        ps = [q for q in near[a] if tuple(sorted((a, q[1]))) not in used][:candidates]
        if ps:
            used |= {tuple(sorted((a, b))) for _, b, _, _ in ps}
            screens.append({"anchor": _spread(v, a, ps[0][2], 4), "pairs": [(i, j, _spread(v, b, j, 2)[1:]) for _, b, i, j in ps]})
    old = defaultdict(list)
    for (a, b), answers in votes.items():
        if a in f.index and b in f.index and len(answers) == 1 and tuple(sorted((f.index[a], f.index[b]))) not in v.again:
            old[a].append(b)
            old[b].append(a)
    n_old = min(int(np.ceil(repeat * len(screens))), len(old)) if repeat > 0 else 0
    for u in rng.permutation(sorted(old))[:n_old]:
        i = f.index[str(u)]
        screens.append({"anchor": [i], "pairs": [(i, f.index[w], []) for w in old[str(u)][:candidates]]})
    return [{**screens[k], "pairs": [screens[k]["pairs"][q] for q in rng.permutation(len(screens[k]["pairs"]))]} for k in rng.permutation(len(screens))]


def _spread(v: Vehicles, a, first: int, n: int) -> list[int]:
    """Photo `first` and up to n - 1 others of vehicle a that show other sides."""
    out, rest = [first], [i for i in v.members[v.find(a)] if i != first]
    while rest and len(out) < n:
        gaps = [min(1 - float(v.photos.x[i] @ v.photos.x[j]) for j in out) for i in rest]
        out.append(rest.pop(int(np.argmax(gaps))))
    return out


def write_page(path: Path, screens: list[dict], photos: Photos, read) -> None:
    img = lambda i: {"uid": photos.crops[i].uid, "src": _thumb(read(photos.crops[i]))}  # noqa: E731
    data = [{"name": D.label(photos.attr[s["anchor"][0]]).replace("_", " ") if photos.attr[s["anchor"][0]].get("make") else "",
             "anchor": [img(i) for i in s["anchor"]],
             "pairs": [{"from": photos.crops[i].uid, **img(j), "more": [img(k)["src"] for k in more]} for i, j, more in s["pairs"]]}
            for s in screens]
    text = (Path(__file__).parent / "page.html").read_text(encoding="utf-8")
    path.write_text(text.replace("__NAME__", path.stem).replace("__DATA__", json.dumps(data).replace("</", "<\\/")), encoding="utf-8")


def ask(photos: Photos, attributes: dict, work: Path, cfg: dict, read, write: bool = True) -> tuple[dict, list]:
    """(what is known so far, screens of the next page). write=False: only the numbers and the screens."""
    votes, model = read_answers(work / "answers")
    v, p = Vehicles(photos, votes, cfg["groups"]["target_precision"]), cfg["photos"]
    screens = make_screens(v, votes, p["screens"], p["candidates"], p["repeat"], cfg["select"]["seed"])
    sizes = [len(m) for m in v.members.values()]
    sides = [len({int(photos.side[i]) for i in m} - {-1}) for m in v.members.values()]
    known = {"photos": len(photos.crops), "answers": quality(votes), "model_names": model_check(model, attributes),
             "vehicles_with_2_or_more_photos": sum(s > 1 for s in sizes), "vehicles_seen_from_2_or_more_sides": sum(s > 1 for s in sides),
             "single_photos": sum(s == 1 for s in sizes), "need_another_look": len(v.again), "contradicting_vehicles": len(v.conflicts),
             "joined_without_a_person": v.joined_alone,
             **{name: {"answered": v.score.answered[k], "may_join_alone": bool(np.isfinite(v.score.auto[k])), "right_when_alone": v.score.right[k]}
                for name, k in (("same_side", False), ("other_side", True))},
             "same_pairs_probably_left": round(sum(q[0] for q in open_pairs(v, votes).values())) if votes else None}
    if write and screens:
        (work / "pages").mkdir(parents=True, exist_ok=True)
        (work / "answers").mkdir(exist_ok=True)
        numbers = [int(m.group(1)) for q in (*(work / "pages").glob("*.html"), *(work / "answers").glob("*.csv")) if (m := re.search(r"page_(\d+)", q.name))]
        path = work / "pages" / f"page_{max(numbers, default=0) + 1:03d}.html"
        write_page(path, screens, photos, read)
        known["next_page"] = str(path)
    known["screens"] = len(screens)
    return known, screens
