"""Internal crops in the distillation run (dataset: internal_dataset, docs/INTERNAL_DATASET.md section 6).

    ds = InternalDataset(root, "train", transform, label_offset=575, occlude_prob=0.3)     # labels 575, 576, ...
    sampler = LookalikeSampler(ds, p=12, k=4, team=3)                                        # which vehicles share a batch
    mixed = MixedSampler(veri_sampler, sampler, offset=len(veri_dataset))                    # batches for ConcatDataset([veri, internal])
    evaluate_internal(encode_fn, root, "val")                                               # what a tracker needs, per video

A tracker compares vehicles that one camera sees within seconds, mostly of similar look. LookalikeSampler builds the batches the same way: teams
of look-alikes (same colour and model, same video, different vehicle), filled up with other vehicles of the same video, and the K images of a
vehicle show different sides. Two look-alikes of DIFFERENT videos may be one car that passed twice, so they never share a batch.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from internal_dataset.read import read_dataset

from .data import TEACHER_SIZE, build_transform, read_image


class InternalDataset(Dataset):
    """Items like VeRiDataset: (img, label, video index, path). label = label_offset + class index."""

    def __init__(self, root, split: str, transform=None, label_offset: int = 0, occlude_prob: float = 0.0):
        self.rows, self.transform, self.occlude_prob = read_dataset(root, split), transform, occlude_prob
        if not self.rows:
            raise ValueError(f"{root}: no crop in split {split!r}")
        self.pids = [r["pid"] for r in self.rows]
        index = {p: i for i, p in enumerate(sorted(set(self.pids)))}
        self.labels, self.num_classes = [label_offset + index[p] for p in self.pids], len(index)
        self.videos = sorted({r["video"] for r in self.rows})
        cam = {v: i for i, v in enumerate(self.videos)}
        self.cams = [cam[r["video"]] for r in self.rows]
        self.same_video = defaultdict(list)
        for i, r in enumerate(self.rows):
            self.same_video[r["video"]].append(i)

    def __len__(self):
        return len(self.rows)

    def _occlude(self, img: Image.Image, i: int) -> Image.Image:
        """Cover 15 to 45 % of one side with another vehicle of the same video: what a box contains when two vehicles meet, i.e. at a swap."""
        others = [j for j in self.same_video[self.rows[i]["video"]] if self.pids[j] != self.pids[i]]
        if not others:
            return img
        u = torch.rand(4).tolist()
        other = read_image(self.rows[others[int(u[0] * len(others))]]["path"]).resize(img.size)
        w, h = img.size
        cut, y = max(1, int(w * (0.15 + 0.3 * u[1]))), int(h * 0.4 * u[2])
        img = img.copy()
        if u[3] < 0.5:  # the other vehicle's right part covers our left side, or the opposite
            img.paste(other.crop((w - cut, 0, w, h - y)), (0, y))
        else:
            img.paste(other.crop((0, 0, cut, h - y)), (w - cut, y))
        return img

    def __getitem__(self, i):
        img = read_image(self.rows[i]["path"])
        if self.occlude_prob > 0 and float(torch.rand(1)) < self.occlude_prob:
            img = self._occlude(img, i)
        return self.transform(img) if self.transform is not None else img, self.labels[i], self.cams[i], str(self.rows[i]["path"])


class LookalikeSampler:
    """Batches of p vehicles x k images. The first vehicle of a team comes from a shuffled queue over all vehicles, the others of the team are its
    look-alikes in the same video, else other vehicles of the same video. Endless; seeded by (seed, epoch).
    At most synthetic_max of the k images are generated views (a vehicle with a single real photo may use k - 1), and none before synthetic_from."""

    def __init__(self, ds: InternalDataset, p: int, k: int, team: int = 3, seed: int = 0, synthetic_max: int = 1, synthetic_from: int = 0):
        self.p, self.k, self.team, self.seed, self.epoch = p, k, team, seed, 0
        self.synthetic, self.synthetic_max, self.synthetic_from = [r["synthetic"] for r in ds.rows], synthetic_max, synthetic_from
        self.images, self.views, self.place = defaultdict(list), [r["view"] for r in ds.rows], {}
        for i, r in enumerate(ds.rows):
            self.images[r["pid"]].append(i)
            self.place[r["pid"]] = (r["video"], r["gid"])
        self.pids = sorted(self.images)
        if len(self.pids) < p:
            raise ValueError(f"internal batches need {p} vehicles, the train split has {len(self.pids)}: lower data.internal.p")
        self.by_video = defaultdict(list)
        for pid in self.pids:
            self.by_video[self.place[pid][0]].append(pid)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _pick_images(self, pid, rng) -> list[int]:
        """k images, first one per visible side, then the rest."""
        order, seen, first, rest = [int(i) for i in rng.permutation(self.images[pid])], set(), [], []
        made = [i for i in order if self.synthetic[i]]
        if made:
            order = [i for i in order if not self.synthetic[i]]
            limit = 0 if self.epoch < self.synthetic_from else self.synthetic_max if len(order) > 1 or self.synthetic_max == 0 else self.k - 1
            made = made[:limit]
            seen = {self.views[i] for i in made} - {"unknown"}
        for i in order:
            (rest if self.views[i] in seen else first).append(i)
            seen.add(self.views[i])
        out = made + (first + rest)[: self.k - len(made)]
        return out + [int(i) for i in rng.choice(order, self.k - len(out))] if len(out) < self.k else out

    def __iter__(self):
        rng, queue = np.random.default_rng([self.seed, self.epoch, 7]), []
        while True:
            chosen, groups = [], {}  # groups: gid -> video, one video per look-alike group in a batch

            def add(pid) -> bool:
                video, gid = self.place[pid]
                if pid in chosen or groups.get(gid, video) != video:
                    return False
                chosen.append(pid)
                groups[gid] = video
                return True

            skipped = 0
            while len(chosen) < self.p:
                if not queue:
                    queue = [int(i) for i in rng.permutation(self.pids)]
                first = queue.pop(0)
                if not add(first):
                    skipped += 1
                    if skipped > 4 * len(self.pids):  # tiny set: every other vehicle clashes with the batch, repeat one
                        chosen.append(first)
                    continue
                video, gid = self.place[first]
                near = [int(q) for q in rng.permutation(self.by_video[video])]
                near.sort(key=lambda q: self.place[q][1] != gid)  # stable: look-alikes first
                size = 1
                for q in near:
                    if size >= self.team or len(chosen) >= self.p:
                        break
                    size += add(q)
            yield [i for pid in chosen for i in self._pick_images(pid, rng)]


class MixedSampler:
    """One batch = a VeRi batch + an internal batch (indices shifted by offset, for a ConcatDataset)."""

    def __init__(self, first, internal: LookalikeSampler, offset: int):
        self.first, self.internal, self.offset = first, internal, offset

    def set_epoch(self, epoch: int) -> None:
        self.first.set_epoch(epoch)
        self.internal.set_epoch(epoch)

    def __len__(self):
        return len(self.first)

    def __iter__(self):
        for a, b in zip(self.first, self.internal):
            yield a + [i + self.offset for i in b]


# ---- evaluation ----------------------------------------------------------------------------------------------------------

def tar_at_far(pos: np.ndarray, neg: np.ndarray, far: float) -> float | None:
    """Share of same-vehicle pairs above the threshold that a share `far` of the different-vehicle pairs passes. None without enough pairs."""
    if not len(pos) or len(neg) * far < 1:
        return None
    return float((pos > np.sort(neg)[::-1][int(len(neg) * far)]).mean())


def scores(feats: np.ndarray, rows: list[dict]) -> dict:
    """Only pairs inside one video count (one threshold for all videos).
    int_tar1       TAR at FAR 1 %, all pairs
    int_tar1_hard  the same against look-alikes only (same group, different vehicle)
    int_top1       a crop against the mean of the other crops of every vehicle in its video: is its own vehicle the best match
    int_top1_hard  the same for crops of vehicles that have a look-alike in the video"""
    x = feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
    pid, gid = np.array([r["pid"] for r in rows]), np.array([r["gid"] for r in rows])
    videos = defaultdict(list)
    for i, r in enumerate(rows):
        videos[r["video"]].append(i)
    pos, neg, hard, right, right_hard = [], [], [], [], []
    for ix in videos.values():
        ix = np.array(ix)
        s, p, g = x[ix] @ x[ix].T, pid[ix], gid[ix]
        a, b = np.triu_indices(len(ix), 1)
        same = p[a] == p[b]
        pos.append(s[a, b][same])
        neg.append(s[a, b][~same])
        hard.append(s[a, b][~same & (g[a] == g[b])])
        ids = np.unique(p)
        if len(ids) < 2:
            continue
        member = (p[None] == ids[:, None]).astype(np.float64)
        total, n = member @ x[ix], member.sum(1)
        for q in range(len(ix)):
            own = int(np.searchsorted(ids, p[q]))
            if n[own] < 2:
                continue
            t = total.copy()
            t[own] -= x[ix[q]]
            sim = (t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)) @ x[ix[q]]
            ok = bool(sim.argmax() == own)
            right.append(ok)
            if ((g == g[q]) & (p != p[q])).any():
                right_hard.append(ok)
    pos, neg, hard = (np.concatenate(v) if v else np.zeros(0) for v in (pos, neg, hard))
    mean = lambda v: float(np.mean(v)) if v else None  # noqa: E731
    return {"int_tar1": tar_at_far(pos, neg, 0.01), "int_tar1_hard": tar_at_far(pos, hard, 0.01), "int_top1": mean(right), "int_top1_hard": mean(right_hard),
            "int_pairs": [len(pos), len(neg), len(hard)]}


def evaluate_internal(encode_fn, root, split: str = "val", batch: int = 128, device: str = "cpu", workers: int = 0) -> dict:
    from .eval_veri import extract_features

    ds = InternalDataset(root, split, build_transform({"size": TEACHER_SIZE}, train=False))
    return scores(extract_features(encode_fn, ds, batch, device, False, workers), ds.rows)


def main(argv=None) -> dict:
    """python -m distill.internal --root <internal set> --checkpoint experiments/<id>/best.pth | --teacher  [--split val] [--device cuda] [--out x.json]"""
    import argparse
    import json

    ap = argparse.ArgumentParser(prog="python -m distill.internal", description=main.__doc__)
    ap.add_argument("--root", required=True)
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--checkpoint")
    who.add_argument("--teacher", action="store_true", help="the FastReID teacher (REID_WEIGHTS / REID_REPO): the reference for the students")
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", help="also write the json to this file (for distill.compare --teacher-internal)")
    a = ap.parse_args(argv)
    if a.teacher:
        from .teacher import build_teacher_cli

        model = build_teacher_cli(a.device)
        encode = lambda x: model(x)[0]  # noqa: E731
    else:
        from .models import load_student

        encode = load_student(a.checkpoint, a.device)[0].encode
    r = evaluate_internal(encode, a.root, a.split, device=a.device)
    text = json.dumps(r, indent=1)
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return r


if __name__ == "__main__":
    main()
