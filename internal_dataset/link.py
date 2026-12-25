"""Loose photos -> vehicles, with the answers of a person where the encoder cannot know (no video, no track, no annotation needed).

What is known about a pair of photos, from strong to weak:
  the folder or file name says the vehicle    known, nobody is asked
  a person said "same" / "different"          wins; a "same", and a "different" that surprises, count only after a second look
  both were cut out of the same photo         different
  a score learned from the answers            similarity, make / model / years, colour and sides together. It joins photos alone only above a level that was
                                              MEASURED to be right, separately for photos of the same side and of different sides
  make / model / years / colour contradict    never joined automatically, only by a person

Two vehicles of one model and colour that nobody told apart may be one car. They are kept, but never used as a pair of different vehicles.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import attributes as A
from . import describe as D
from .groups import edges, same_frame, side_means, unit
from .views import described_azimuths

SAME, DIFFERENT, UNSURE = "same", "different", "unsure"
ANSWER_FIELDS = ("uid_a", "uid_b", "answer")
MODEL, COLOUR, OTHER = 5, 6, 7  # columns of Photos.compare
LOOKALIKES = 15  # nearest photos whose mean is taken as "this model in this colour"
SURPRISE = 0.5  # a "different" is asked again when the score gives "same" at least this chance


# ---- answers ---------------------------------------------------------------------------------------------------------------

def read_answers(folder) -> tuple[dict, dict]:
    """All *.csv of the folder in order of their names -> ({(uid, uid): [answers in order]}, {uid: True if its model name is right})."""
    votes, model = defaultdict(list), {}
    for path in sorted(Path(folder).glob("*.csv")):
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if set(ANSWER_FIELDS) - set(r):
                    raise SystemExit(f"{path}: expected the columns {ANSWER_FIELDS}")
                if r["uid_b"] == "#model":
                    model[r["uid_a"]] = r["answer"] == "right"
                elif r["answer"] in (SAME, DIFFERENT, UNSURE):
                    votes[tuple(sorted((r["uid_a"], r["uid_b"])))].append(r["answer"])
                else:
                    raise SystemExit(f"{path}: unknown answer {r['answer']!r}")
    return dict(votes), model


def quality(votes: dict) -> dict:
    """How often a second look gave the same answer as the first one: how far the answers can be trusted."""
    out = {"pairs": len(votes)}
    for a in (SAME, DIFFERENT):
        again = [v[1] == a for v in votes.values() if len(v) > 1 and v[0] == a]
        out[f"{a}_first"] = sum(v[0] == a for v in votes.values())
        out[f"{a}_confirmed"] = f"{sum(again)} of {len(again)}"
    return out


def verdict(v: list, p: float) -> tuple[str | None, bool]:
    """(final answer or None, ask again?) from the answers about a pair and its score p."""
    same, diff, n = v.count(SAME), v.count(DIFFERENT), len(v)
    if same == diff == 0:
        return UNSURE, False
    if same > diff:
        return (SAME, False) if same >= 2 else (None, n < 3)
    if diff > same:
        return (DIFFERENT, False) if diff >= 2 or p < SURPRISE else (None, n < 3)
    return (None, True) if n < 4 else (UNSURE, False)


# ---- photos and pairs ----------------------------------------------------------------------------------------------------------

def colour_of(attr: dict, pixels) -> np.ndarray:
    """Colour probabilities: the described colour and, when given, the pixel rule."""
    p = np.full(len(A.COLOURS), 1 / len(A.COLOURS))
    if attr.get("colour"):
        p = np.full(len(A.COLOURS), 0.1 / (len(A.COLOURS) - 1))
        p[A.COLOURS.index(attr["colour"])] = 0.9
    if pixels is not None:
        p = p * (pixels + 0.02)
    return p / p.sum()


class Photos:
    """The photos, what is known about them, and the pairs worth a look. crops need feat; azimuth comes from the descriptions when it is not known.

    z = feature without the mean of its side (groups.side_means). It is still mostly paint and model, so among look-alikes all pairs score the same.
    Subtracting the mean of the nearest photos (r) leaves what is individual."""

    def __init__(self, crops, attributes: dict, k: int = 20):
        self.crops, self.index = crops, {c.uid: i for i, c in enumerate(crops)}
        self.attr = [attributes.get(c.uid, {}) for c in crops]
        described_azimuths(crops, attributes)
        self.az = np.array([np.nan if c.azimuth is None else c.azimuth for c in crops])
        self.side = np.where(np.isnan(self.az), -1, np.round(np.nan_to_num(self.az) / 45).astype(int) % 8)
        self.x = unit(np.stack([c.feat for c in crops]))
        mean = side_means(self.x, self.side)
        self.z = unit(self.x - np.stack([mean[int(s)] for s in self.side]))
        near, r = min(LOOKALIKES, len(crops) - 1), self.z.copy()
        for start in range(0, len(crops), 2048):
            sim = self.z[start:start + 2048] @ self.z.T
            top = np.argpartition(-sim, near - 1, axis=1)[:, :near] if near else np.zeros((len(sim), 0), int)
            r[start:start + 2048] -= self.z[top].sum(1) / (near + 2)
        self.r = unit(r)
        self.colour = np.stack([colour_of(a, None) for a in self.attr])
        self.apart = {tuple(sorted((i, j))) for i, js in same_frame([[c] for c in crops]).items() for j in js}
        pairs = {(int(i), int(j)) for x in (self.x, self.z, self.r) for i, j, _ in zip(*edges(x, k))}
        for s in np.unique(self.side):  # and the best of every side, else other sides would rarely be among the nearest
            ix = np.flatnonzero(self.side == s)
            for start in range(0, len(crops), 2048):
                top = np.argsort(-(self.z[start:start + 2048] @ self.z[ix].T), 1, kind="stable")[:, : max(3, k // 4) + 1]
                pairs |= {tuple(sorted((i, int(ix[j])))) for i, row in enumerate(top, start) for j in row if ix[j] != i}
        self.pairs = np.array(sorted(pairs - self.apart), int).reshape(-1, 2)
        self.facts = self.compare(self.pairs[:, 0], self.pairs[:, 1])
        self.other_side = self.facts[:, OTHER] > 0.5
        self.scale = (self.facts.mean(0), self.facts.std(0) + 1e-6) if len(self.pairs) else (0.0, 1.0)

    def compare(self, i, j) -> np.ndarray:
        """What the score sees of the pairs (i, j): similarity without the side, and without the look-alikes (each for the same side and for another side),
        plain similarity on the same side, model, colour, other side, how far apart the sides are."""
        i, j = np.asarray(i, int), np.asarray(j, int)
        gap = np.abs((self.az[i] - self.az[j] + 180) % 360 - 180)
        other = ~(gap <= 50)  # an unknown side counts as another side
        z, r, x = ((f[i] * f[j]).sum(1) for f in (self.z, self.r, self.x))
        model = np.array([{True: 1.0, False: -1.0, None: 0.0}[D.same_model(self.attr[a], self.attr[b])] for a, b in zip(i, j)]).reshape(-1)
        colour = np.array([A.compatible(self.colour[a], self.colour[b])[0, 0] for a, b in zip(i, j)]).reshape(-1)
        return np.c_[z * ~other, z * other, r * ~other, r * other, x * ~other, model, colour, other, np.nan_to_num(gap, nan=90.0) / 180]

    def contradict(self, facts) -> np.ndarray:
        return (facts[:, MODEL] < 0) | (facts[:, COLOUR] < 0.2)


# ---- how sure is a pair ------------------------------------------------------------------------------------------------------

def lower_bound(good: float, n: int, z: float = 1.28) -> float:
    """What the true share is at least, with 90 % certainty, when `good` of `n` checks were right (Wilson)."""
    if n == 0:
        return 0.0
    p = good / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


PRIOR = np.array([-3.0, 0.8, 0.8, 0.8, 0.8, 0.5, 0.7, 0.7, 0.0, 0.0])  # constant, then the columns of Photos.compare in units of their spread: before any answer


def fit_score(facts, same, strength: float = 1.0) -> np.ndarray:
    """Logistic regression that starts from PRIOR and moves away from it as answers come in."""
    x, y, w = np.c_[np.ones(len(facts)), facts], np.asarray(same, float), PRIOR.copy()

    def loss(w):
        t = x @ w
        return (np.logaddexp(0, t) - y * t).sum() + strength / 2 * ((w - PRIOR) ** 2).sum()

    now = loss(w)
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        h = (x * (p * (1 - p))[:, None]).T @ x + strength * np.eye(len(w))
        step = np.linalg.solve(h, x.T @ (y - p) - strength * (w - PRIOR))
        while (new := loss(w + step)) > now and np.abs(step).max() > 1e-6:  # a full Newton step can overshoot
            step /= 2
        w, gain, now = w + step, now - new, new
        if gain < 1e-8:
            break
    return w


class Score:
    """P(one vehicle) of a pair, learned from the answers. auto[other side?] = score above which pairs may be joined without a person: the lowest one
    above which the share of right joins is at least `target` with 90 % certainty, on answers that the score did not see (5 parts, each scored by the
    other four). Infinite until the answers prove it."""

    def __init__(self, photos: Photos, known: list, target: float):
        self.photos, self.auto = photos, {False: np.inf, True: np.inf}
        self.answered, self.right = {False: 0, True: 0}, {False: None, True: None}
        if not known:
            self.w = PRIOR
            return
        i, j, same = (np.array(c) for c in zip(*known))
        facts = photos.compare(i, j)
        x, other = self._scaled(facts), facts[:, OTHER] > 0.5
        # Two random photos are practically never one vehicle. Without such pairs the score, fitted on promising pairs only, trusts all the others too much.
        rng, n = np.random.default_rng(0), len(photos.crops)
        a, b = rng.integers(0, n, (2, min(len(x), 1000)))
        asked = {tuple(sorted(q)) for q in zip(i.tolist(), j.tolist())}
        free = np.array([u != v and tuple(sorted((u, v))) not in asked for u, v in zip(a.tolist(), b.tolist())], bool)
        x0 = self._scaled(photos.compare(a[free], b[free]))
        fit = lambda m: fit_score(np.r_[x[m], x0], np.r_[same[m], np.zeros(len(x0))])  # noqa: E731
        self.w = fit(np.ones(len(x), bool))
        fold = rng.permutation(len(x)) % 5
        unseen = np.zeros(len(x))
        for f in range(5):
            unseen[fold == f] = np.c_[np.ones((fold == f).sum()), x[fold == f]] @ fit(fold != f)
        for kind in (False, True):
            s, good = unseen[other == kind], same[other == kind] >= 0.5
            order, self.answered[kind] = np.argsort(-s), len(s)
            hits = np.cumsum(good[order])
            for n in range(len(order), 0, -1):
                if lower_bound(hits[n - 1], n) >= target:
                    self.auto[kind], self.right[kind] = float(s[order[n - 1]]), round(float(hits[n - 1] / n), 4)
                    break

    def _scaled(self, facts):
        return (facts - self.photos.scale[0]) / self.photos.scale[1]

    def __call__(self, facts) -> np.ndarray:
        return np.c_[np.ones(len(facts)), self._scaled(facts)] @ self.w

    def p(self, facts) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(self(facts), -30, 30)))


# ---- vehicles -------------------------------------------------------------------------------------------------------------------

class Vehicles:
    """The photos joined so far. label[i] = vehicle of photo i; different(a, b): a person, a common photo or two known vehicles (Crop.vehicle, from the
    folder or file name) prove that two vehicles are not one;
    again: the pairs that need another look; conflicts: vehicles whose answers contradict each other after all looks."""

    def __init__(self, photos: Photos, votes: dict, target: float):
        self.photos, ix = photos, photos.index
        known = [(ix[a], ix[b], v) for (a, b), v in votes.items() if a in ix and b in ix]
        clear = [(i, j, v.count(SAME), v.count(DIFFERENT)) for i, j, v in known]  # "cannot tell" teaches nothing
        self.score = Score(photos, [(i, j, s / (s + d)) for i, j, s, d in clear if s + d], target)
        self.p = self.score.p(photos.facts) if len(photos.pairs) else np.zeros(0)
        p = self.score.p(photos.compare([i for i, _, _ in known], [j for _, j, _ in known])) if known else []
        final = [(i, j, len(v), *verdict(v, q)) for (i, j, v), q in zip(known, p)]
        self.again = {tuple(sorted((i, j))) for i, j, _, _, more in final if more}

        n = len(photos.crops)
        self.parent, self.members, self.banned = list(range(n)), {i: [i] for i in range(n)}, defaultdict(set)
        self.known, first = {i: c.vehicle for i, c in enumerate(photos.crops) if c.vehicle is not None}, {}
        for i, name in list(self.known.items()):
            self._join(first.setdefault(name, i), i)
        for i, j, _, v, _ in final:
            if v == SAME and not self.different(i, j):
                self._join(i, j)
        wrong = set()
        for i, j in [*photos.apart, *((i, j) for i, j, _, v, _ in final if v == DIFFERENT)]:
            a, b = self.find(i), self.find(j)
            if a == b:
                wrong.add(a)  # "A is B", "B is C", "A is not C": one of the answers is wrong, ask all of them again
            else:
                self.banned[a].add(b)
                self.banned[b].add(a)
        self.again |= {tuple(sorted((i, j))) for i, j, looks, _, _ in final if looks < 3 and self.find(i) == self.find(j) and self.find(i) in wrong}

        s = self.score(photos.facts) if len(photos.pairs) else np.zeros(0)
        auto = (s >= np.where(photos.other_side, self.score.auto[True], self.score.auto[False])) & ~photos.contradict(photos.facts)
        self.joined_alone = 0
        for e in np.flatnonzero(auto)[np.argsort(-s[auto], kind="stable")]:
            i, j = photos.pairs[e]
            a, b = self.find(i), self.find(j)
            if a != b and not self.different(a, b) and tuple(photos.pairs[e]) not in self.again and self._fits(a, b):
                self._join(i, j)
                self.joined_alone += 1
        self.conflicts = {self.find(i) for i in wrong}
        self.label = np.array([self.find(i) for i in range(n)])

    def find(self, i) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return int(i)

    def _join(self, i, j):
        a, b = self.find(i), self.find(j)
        if a == b:
            return
        if len(self.members[a]) < len(self.members[b]):
            a, b = b, a
        self.parent[b] = a
        if b in self.known:
            self.known[a] = self.known[b]
        self.members[a] += self.members.pop(b)
        for c in self.banned.pop(b, set()):
            self.banned[c].discard(b)
            self.banned[c].add(a)
            self.banned[a].add(c)

    def _fits(self, a, b) -> bool:
        """An automatic join must not contradict any pair of the two vehicles: model, colour, and photos of the same side must look like one vehicle."""
        i, j = (g.ravel() for g in np.meshgrid(self.members[a][:12], self.members[b][:12], indexing="ij"))
        facts = self.photos.compare(i, j)
        here = facts[:, OTHER] < 0.5
        return not self.photos.contradict(facts).any() and (not here.any() or self.score.p(facts[here]).min() >= 0.5)

    def different(self, a, b) -> bool:
        a, b = self.find(a), self.find(b)
        return b in self.banned[a] or (a in self.known and b in self.known and self.known[a] != self.known[b])


def drop_wrong_models(model: dict, attributes: dict) -> dict:
    """The descriptions without the names that a person called wrong. The wrong name stays in `not_model`, for the other photos of that vehicle."""
    out = dict(attributes)
    for uid, ok in model.items():
        a = attributes.get(uid, {})
        if not ok and a.get("make"):
            out[uid] = {**a, "make": None, "model": None, "years": None, "not_model": D.model_key(a) or (a["make"], None)}
    return out


def model_check(model: dict, attributes: dict) -> dict:
    """How often the described model was right, by the person's clicks on the pages."""
    seen = [ok for uid, ok in model.items() if attributes.get(uid, {}).get("make") or attributes.get(uid, {}).get("not_model")]
    return {"checked": len(seen), "right": round(float(np.mean(seen)), 3) if seen else None}
