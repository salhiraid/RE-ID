"""From embeddings to two kinds of labels, which must not be mixed up:

  identity  "the same physical vehicle"         -> positives for the re-ID losses
  group     "same model, same colour" (look-alikes) -> HARD NEGATIVES when the identity differs

Two white cars of one model are one group and two identities. Training them as one identity would teach the model to ignore exactly the
details that separate two look-alikes in a swap. So groups only decide which vehicles are put in the same batch.

Nodes are tracklets (or single crops when nothing links them). Two nodes seen in the same frame of the same video are different vehicles for
certain (cannot-link); this needs no annotation.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def unit(x) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def safe_parts(crops, overlap: float = 0.15, gap_steps: float = 3.0) -> list:
    """Cut the tracks of a tracker where it can have changed vehicle: the crops whose box touches another track's box (intersection over the
    smaller box > overlap) are left out, and a track is cut there and at every gap (> gap_steps x its usual frame step). Between two such
    moments a track follows one vehicle. This matters because the encoder cannot see a swap between two look-alikes."""
    frames, tracks, parts = defaultdict(list), defaultdict(list), []
    for c in crops:
        tracks[(c.video, c.track)].append(c)
        if c.box is not None and c.frame is not None:
            frames[(c.video, c.frame)].append(c)

    def touches(c):
        for o in frames[(c.video, c.frame)] if c.box is not None and c.frame is not None else ():
            if o.track != c.track:
                w = min(c.box[0] + c.box[2], o.box[0] + o.box[2]) - max(c.box[0], o.box[0])
                h = min(c.box[1] + c.box[3], o.box[1] + o.box[3]) - max(c.box[1], o.box[1])
                if w > 0 and h > 0 and w * h > overlap * min(c.box[2] * c.box[3], o.box[2] * o.box[3]):
                    return True
        return False

    for _, cs in sorted(tracks.items()):
        cs.sort(key=lambda c: (c.frame or 0, c.uid))
        steps = np.diff([c.frame for c in cs]) if all(c.frame is not None for c in cs) else []
        limit, cur, last = gap_steps * float(np.median(steps)) if len(steps) else np.inf, [], None
        for c in cs:
            bad = touches(c)
            if cur and (bad or (last is not None and c.frame is not None and c.frame - last > limit)):
                parts.append(cur)
                cur = []
            last = c.frame
            if not bad:
                cur.append(c)
        if cur:
            parts.append(cur)
    return parts


def split_points(feats, max_cos: float, min_len: int = 3) -> list[int]:
    """Start index of every part of one tracklet (features in time order). A tracklet that jumped to another vehicle (a swap) is cut where the
    mean features before and after differ most, while their cosine is below max_cos."""
    x, starts, todo = unit(feats), {0}, [(0, len(feats))]
    while todo:
        a, b = todo.pop()
        if b - a < 2 * min_len:
            continue
        head, tail = np.cumsum(x[a:b], 0), np.cumsum(x[a:b][::-1], 0)[::-1]
        cuts = np.arange(min_len, b - a - min_len + 1)
        cos = (unit(head[cuts - 1]) * unit(tail[cuts])).sum(1)
        i = int(cos.argmin())
        if cos[i] < max_cos:
            m = a + int(cuts[i])
            starts.add(m)
            todo += [(a, m), (m, b)]
    return sorted(starts)


def edges(x, k: int = 30, min_cos: float = 0.0, chunk: int = 2048, within=None):
    """(i, j, cos) of the mutual k-nearest-neighbour pairs with i < j, best first. within: a key per node (its video); neighbours are then
    searched among the nodes with the same key only, so that a large set does not fill the k places with nodes that may not be joined."""
    x = unit(x)
    if within is not None:
        groups, found = defaultdict(list), []
        for n, key in enumerate(within):
            groups[key].append(n)
        for ix in (np.array(g) for g in groups.values()):
            i, j, s = edges(x[ix], k, min_cos, chunk)
            found.append((ix[i], ix[j], s))
        i, j, s = (np.concatenate(c) for c in zip(*found))
        order = np.lexsort((j, i, -s))
        return i[order], j[order], s[order]
    n, k = len(x), min(k, len(x) - 1)
    if k < 1:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32)
    nn, sim = np.empty((n, k), np.int64), np.empty((n, k), np.float32)
    for a in range(0, n, chunk):
        s = x[a:a + chunk] @ x.T
        s[np.arange(len(s)), np.arange(a, a + len(s))] = -2
        nn[a:a + chunk] = np.argpartition(-s, k - 1, axis=1)[:, :k]
        sim[a:a + chunk] = np.take_along_axis(s, nn[a:a + chunk], 1)
    i, j, s = np.repeat(np.arange(n), k), nn.ravel(), sim.ravel()
    code = i * n + j
    keep = (i < j) & np.isin(code, j * n + i) & (s >= min_cos)
    i, j, s = i[keep], j[keep], s[keep]
    order = np.lexsort((j, i, -s))
    return i[order], j[order], s[order]


def cluster(x, threshold: float, cannot=None, allowed=None, k: int = 30, pairs=None, tag=None) -> np.ndarray:
    """Cluster label per node. Pairs are visited from the most similar down; two clusters are joined when the cosine of their mean features is
    still >= threshold and no pair between them is forbidden. cannot: {node: set of nodes}; allowed(i, j) -> bool for a candidate pair.
    tag: something per node that is one and the same in a cluster (None = unknown, goes with all)."""
    x, n = unit(x), len(x)
    parent, total, members = np.arange(n), x.astype(np.float64).copy(), {i: [i] for i in range(n)}
    cannot = cannot or {}
    banned = {i: set(cannot.get(i, ())) for i in range(n)}
    tag = list(tag) if tag is not None else [None] * n

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j, s in zip(*(pairs if pairs is not None else edges(x, k, threshold))):
        if s < threshold:
            break
        a, b = find(i), find(j)
        if a == b or (allowed is not None and not allowed(i, j)):
            continue
        if len(members[a]) < len(members[b]):
            a, b = b, a
        if None not in (tag[a], tag[b]) and tag[a] != tag[b]:
            continue
        if any(m in banned[a] for m in members[b]) or (unit(total[a]) * unit(total[b])).sum() < threshold:
            continue
        parent[b] = a
        total[a] += total[b]
        members[a] += members.pop(b)
        banned[a] |= banned.pop(b)
        tag[a] = tag[b] if tag[a] is None else tag[a]
    roots = [find(i) for i in range(n)]
    number = {r: c for c, r in enumerate(dict.fromkeys(roots))}
    return np.array([number[r] for r in roots])


def side_means(x, side) -> dict:
    """{side: mean feature of the images that show it}, closer to the mean of all where a side has few images. An encoder puts two different cars seen
    from the front closer than the front and the rear of one car; without the mean of the side, images of different sides can be compared."""
    x, side = np.asarray(x), np.asarray(side)
    return {int(s): (x[side == s].sum(0) + 5 * x.mean(0)) / ((side == s).sum() + 5) for s in np.unique(side)}


def same_frame(nodes) -> dict:
    """nodes: list of crop lists. {node: nodes that share a (video, frame) with it}."""
    at, out = defaultdict(set), defaultdict(set)
    for n, cs in enumerate(nodes):
        for c in cs:
            if c.frame is not None:
                at[(c.video, c.frame)].add(n)
    for ns in at.values():
        for n in ns:
            out[n] |= ns - {n}
    return dict(out)


def pair_scores(pred, truth) -> dict:
    """Pairwise precision / recall of a clustering against the true vehicle of every node (nodes with truth None are ignored)."""
    keep = [i for i, t in enumerate(truth) if t is not None]
    pred, truth = np.asarray(pred)[keep], np.unique(np.asarray([truth[i] for i in keep]), return_inverse=True)[1]
    pairs = lambda c: float((c * (c - 1) / 2).sum())  # noqa: E731
    both = pairs(np.unique(np.c_[pred, truth], axis=0, return_counts=True)[1])
    in_pred, in_truth = pairs(np.bincount(pred)), pairs(np.bincount(truth))
    return {"precision": both / in_pred if in_pred else 1.0, "recall": both / in_truth if in_truth else 0.0, "pairs": int(in_pred)}


def calibrate(x, truth, cannot, target_precision: float, within=None, k: int = 30, steps: int = 60, min_pairs: int = 50) -> tuple[float, list]:
    """Similarity threshold for `cluster`, measured on annotated nodes, plus the whole curve. The candidates are neighbour similarities, denser
    at the top where the true pairs are, so the scale of the encoder does not matter. The search runs from strict to loose and stops at the first one whose clusters
    miss target_precision; of the thresholds before it, the strictest with (nearly) the best recall is taken, not the loosest that still passes.
    Fewer than min_pairs joined pairs prove nothing and never decide."""
    pairs, curve, passed = edges(x, k, -1.0, within=within), [], []
    ranks = np.unique(np.geomspace(1, max(len(pairs[2]), 1), steps).astype(int)) - 1
    for t in np.unique(pairs[2][ranks])[::-1] if len(pairs[2]) else ():
        r = {"threshold": round(float(t), 5), **{m: round(v, 4) for m, v in pair_scores(cluster(x, t, cannot, pairs=pairs), truth).items()}}
        curve.append(r)
        if r["pairs"] >= min_pairs:
            if r["precision"] < target_precision:
                break
            passed.append(r)
    if not passed:
        why = "no pair of neighbours was found" if not curve else (f"precision is {curve[-1]['precision']} at the strictest usable threshold" if curve[-1]["pairs"] >= min_pairs
               else f"at most {max(r['pairs'] for r in curve)} pairs were joined and {min_pairs} are needed: use more annotated videos")
        raise SystemExit(f"no similarity threshold with a pair precision of {target_precision} could be established on {len(x)} nodes: {why}")
    best = max(r["recall"] for r in passed)
    return next(r["threshold"] for r in passed if r["recall"] >= best - 0.005), curve


def lookalike_threshold(x, vehicles, percentile: float = 25.0) -> float:
    """Two different vehicles are look-alikes when they are as similar as one vehicle is to itself in another view: the given percentile of the
    cosines between crops (or parts) of the same vehicle."""
    x, by = unit(x), defaultdict(list)
    for i, v in enumerate(vehicles):
        if v is not None:
            by[v].append(i)
    cos = [(x[ix] @ x[ix].T)[np.triu_indices(len(ix), 1)] for ix in by.values() if len(ix) > 1]
    if not cos:
        raise ValueError("no vehicle has two items")
    return float(np.percentile(np.concatenate(cos), percentile))
