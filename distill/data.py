"""VeRi-776 in FastReID layout: <root>/image_train | image_query | image_test / <pid>_c<cam>_*.jpg.

Usage:
    ds = VeRiDataset(root, "train", build_transform(aug_cfg, train=True))
    img, label, cam, path = ds[0]          # img: float32 (3, H, W), RGB, 0..255 (the models normalise themselves)
    ds.labels, ds.num_classes              # train: class index per image, 575 for VeRi

Train labels follow FastReID exactly (fastreid/data/datasets/veri.py + data/common.py, pinned commit 41c3d6f):
the dataset renames every train pid to the STRING "veri_<int(pid)>" and CommDataset relabels with
`sorted(set(pids))`, i.e. LEXICOGRAPHIC string order ("veri_10" < "veri_100" < "veri_2" < ...), not numeric order.
The teacher's 575 classifier rows follow that order (see train_pid_map). Query / test labels are the raw int pids.
Cameras are 0-indexed like FastReID (c001 -> 0).

Label order: `label_order="string"` (default, the rule above) or `"numeric"` (classes sorted by int pid, which is what an older FastReID with
plain int pids would give). If the teacher's classifier rows follow another order than the dataset's, nothing lines up (teacher top-1 at chance):
`python -m distill.check_labels` finds the order and the missing pid from the teacher itself (config keys data.label_order, data.exclude_pids).

Label map (`label_map=<label_map.json>`, config data.label_map): written by `python -m distill.check_labels --write-map`, it records for every
train pid the teacher classifier ROW that recognises it (the rows of the released teacher follow neither the string nor the numeric order) and
the pids the teacher never saw. With a map the train label of a pid IS its teacher row (0..n_rows-1, num_classes = n_rows), the excluded pids
are dropped from TRAIN, label_order / exclude_pids are ignored, and a train pid that is neither mapped nor excluded is an error.

Label count: the released teacher has 575 classifier rows but the official VeRi-776 image_train has 576 ids, so on a full
copy the sorted-string relabel can shift every class after a missing id. Use `exclude_pids` (raw pids dropped from TRAIN only,
before the relabel) and `check_label_count`; `python -m distill.check_labels` finds the shift against the real teacher.

Junk: files named "-1_c..." are skipped. (FastReID's own regex .search() on the full path reads "-1_c001" as pid 1, so its
`pid == -1` check never fires; the official VeRi-776 has no such files, so the two agree on the real data.)

Transforms mirror fastreid/data/transforms/build.py: PIL Resize bicubic, flip, Pad + RandomCrop, optional ColorJitter,
ToTensor without /255, RandomErasing on the tensor; eval = resize only (same pixels as encoders.fastreid.to_batch).
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T

TEACHER_SIZE = (256, 256)  # (H, W) = SIZE_TEST of the teacher config
SPLIT_DIRS = {"train": "image_train", "query": "image_query", "test": "image_test"}
_NAME = re.compile(r"^(-?\d+)_c(\d\d\d)")
IMAGENET_MEAN_255 = (0.485 * 255, 0.456 * 255, 0.406 * 255)  # FastReID's INPUT.REA.VALUE

DEFAULT_AUG = {
    "size": TEACHER_SIZE,
    "flip_prob": 0.5,  # 0 = off
    "pad": 10,  # Pad(pad) + RandomCrop(size); 0 = off
    "erase_prob": 0.5,  # RandomErasing; 0 = off
    "erase_value": IMAGENET_MEAN_255,
    "color_jitter": None,  # or {"prob": .5, "brightness": .15, "contrast": .15, "saturation": .1, "hue": .1}
    # what our road cameras do to an image, applied to the original crop (all off by default)
    "low_res_prob": 0.0,  # shrink so that the shorter side has low_res_px[0]..[1] pixels: a far vehicle
    "low_res_px": (24, 64),
    "blur_prob": 0.0,  # motion blur of 3, 5 or 7 % of the width, along the road
    "jpeg_prob": 0.0,  # JPEG / video compression, quality 25..70
}


def parse_dir(directory) -> list[tuple[Path, int, int]]:
    """Sorted [(path, pid, cam0)] of the jpgs in directory; pid -1 skipped, cam 0-indexed."""
    out = []
    for path in sorted(Path(directory).glob("*.jpg")):
        m = _NAME.match(path.name)
        if m is None:
            raise ValueError(f"{path.name}: does not look like <pid>_c<cam>...jpg")
        pid, cam = int(m.group(1)), int(m.group(2))
        if pid == -1:
            continue
        out.append((path, pid, cam - 1))
    if not out:
        raise FileNotFoundError(f"no VeRi images found in {directory}")
    return out


LABEL_ORDERS = ("string", "numeric")


def load_label_map(path) -> dict:
    """label_map.json -> {"pid_to_row": {int: int}, "excluded_pids": [int], "n_rows": int, "sha256": file hash, "path": str}; validated."""
    import hashlib
    import json

    raw = Path(path).read_bytes()
    obj = json.loads(raw)
    try:
        pid_to_row = {int(k): int(v) for k, v in obj["pid_to_row"].items()}
        excluded, n_rows = sorted({int(p) for p in obj.get("excluded_pids", [])}), int(obj["n_rows"])
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"{path}: not a label map (needs pid_to_row, n_rows, excluded_pids): {exc!r}") from exc
    rows = list(pid_to_row.values())
    if len(set(rows)) != len(rows) or any(not 0 <= r < n_rows for r in rows):
        raise ValueError(f"{path}: pid_to_row must map the pids to distinct rows in 0..{n_rows - 1}")
    if set(excluded) & set(pid_to_row):
        raise ValueError(f"{path}: pids both mapped and excluded: {sorted(set(excluded) & set(pid_to_row))}")
    return {"pid_to_row": pid_to_row, "excluded_pids": excluded, "n_rows": n_rows, "sha256": hashlib.sha256(raw).hexdigest(), "path": str(path)}


def train_pid_map(pids, order: str = "string") -> dict[int, int]:
    """raw pid -> class index. order "string": FastReID's rule, sorted(f"veri_{pid}") (string order), enumerate; "numeric": sorted by int pid."""
    if order not in LABEL_ORDERS:
        raise ValueError(f"label_order must be one of {list(LABEL_ORDERS)}, got {order!r}")
    uniq = {int(p) for p in pids}
    ranked = sorted(uniq, key=int) if order == "numeric" else sorted(uniq, key=lambda p: f"veri_{p}")
    return {p: i for i, p in enumerate(ranked)}


class ToTensor255:
    """PIL RGB -> float32 (3, H, W) in 0..255 (FastReID's ToTensor)."""

    def __call__(self, img):
        return torch.from_numpy(np.asarray(img, dtype=np.float32)).permute(2, 0, 1).contiguous()


class CameraEffects:
    """Low resolution, motion blur, compression on a PIL image, each with its own probability (torch's random state, as the other steps)."""

    def __init__(self, low_res_prob: float, low_res_px, blur_prob: float, jpeg_prob: float):
        self.low, self.px, self.blur, self.jpeg = low_res_prob, tuple(low_res_px), blur_prob, jpeg_prob

    def __call__(self, img):
        r = torch.rand(6).tolist()
        w, h = img.size
        if r[0] < self.low:
            side = self.px[0] + r[1] * (self.px[1] - self.px[0])
            if side < min(w, h):
                s = side / min(w, h)
                img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        if r[2] < self.blur:
            n = max(3, int(img.size[0] * (0.03, 0.05, 0.07)[int(r[3] * 3)])) // 2  # mean over 2n + 1 pixels, horizontal only
            c = np.cumsum(np.pad(np.asarray(img, np.float64), ((0, 0), (n + 1, n), (0, 0)), "edge"), axis=1)
            img = Image.fromarray(((c[:, 2 * n + 1:] - c[:, :-2 * n - 1]) / (2 * n + 1)).round().astype(np.uint8))
        if r[4] < self.jpeg:
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=int(25 + 45 * r[5]))
            img = Image.open(buf).convert("RGB")
        return img


def build_transform(cfg: dict | None = None, train: bool = True):
    """Train: [CameraEffects], Resize, flip, Pad + RandomCrop, ColorJitter, ToTensor255, RandomErasing. Eval: Resize + ToTensor255. cfg keys: DEFAULT_AUG."""
    cfg = {**DEFAULT_AUG, **(cfg or {})}
    unknown = set(cfg) - set(DEFAULT_AUG)
    if unknown:
        raise ValueError(f"unknown augmentation keys {sorted(unknown)}; allowed: {sorted(DEFAULT_AUG)}")
    size = tuple(int(s) for s in cfg["size"])
    steps = [T.Resize(size, interpolation=T.InterpolationMode.BICUBIC)]
    if not train:
        return T.Compose(steps + [ToTensor255()])
    if cfg["low_res_prob"] > 0 or cfg["blur_prob"] > 0 or cfg["jpeg_prob"] > 0:
        steps.insert(0, CameraEffects(cfg["low_res_prob"], cfg["low_res_px"], cfg["blur_prob"], cfg["jpeg_prob"]))
    if cfg["flip_prob"] > 0:
        steps.append(T.RandomHorizontalFlip(p=cfg["flip_prob"]))
    if cfg["pad"] > 0:
        steps += [T.Pad(int(cfg["pad"]), padding_mode="constant"), T.RandomCrop(size)]
    cj = cfg["color_jitter"]
    if cj:
        steps.append(T.RandomApply([T.ColorJitter(cj.get("brightness", 0.15), cj.get("contrast", 0.15), cj.get("saturation", 0.1), cj.get("hue", 0.1))], p=cj.get("prob", 0.5)))
    steps.append(ToTensor255())
    if cfg["erase_prob"] > 0:
        steps.append(T.RandomErasing(p=cfg["erase_prob"], value=list(cfg["erase_value"])))
    return T.Compose(steps)


def read_image(path) -> Image.Image:
    img = Image.open(path)
    try:
        img = ImageOps.exif_transpose(img)  # as fastreid.data.data_utils.read_image
    except Exception:
        pass
    return img.convert("RGB")


class VeRiDataset(Dataset):
    """split in train | query | test. Items: (img, label, cam0, path). Train label = FastReID class index, else raw pid.
    exclude_pids: raw int pids dropped from the TRAIN split before the relabel (ignored for query / test).
    label_order: "string" (FastReID's) or "numeric", how the train classes are ordered (see the module docstring).
    label_map: path of a label_map.json (or the dict of load_label_map): labels = the teacher rows, excluded pids dropped, the two above ignored."""

    def __init__(self, root, split: str = "train", transform=None, exclude_pids=(), items=None, label_order: str = "string", label_map=None):
        if split not in SPLIT_DIRS:
            raise ValueError(f"split must be one of {sorted(SPLIT_DIRS)}, got {split!r}")
        self.root, self.split, self.transform = Path(root), split, transform
        items = list(items) if items is not None else parse_dir(self.root / SPLIT_DIRS[split])  # items: pre-parsed [(path, pid, cam0)] (distill.check_data)
        self.label_map = (label_map if isinstance(label_map, dict) else load_label_map(label_map)) if label_map is not None and split == "train" else None
        self.dropped_images = 0
        if self.label_map is not None:
            lm = self.label_map
            unknown = sorted({it[1] for it in items} - set(lm["pid_to_row"]) - set(lm["excluded_pids"]))
            if unknown:
                raise ValueError(f"train pids {unknown[:10]}{' ...' if len(unknown) > 10 else ''} ({len(unknown)}) are neither mapped nor excluded in {lm['path']}: "
                                 "the map was made for another copy of VeRi; re-run python -m distill.check_labels --write-map")
            kept = [it for it in items if it[1] in lm["pid_to_row"]]
            self.dropped_images = len(items) - len(kept)
            items = kept
            if not items:
                raise ValueError(f"{lm['path']}: no train image is left after dropping the excluded pids")
        elif split == "train" and exclude_pids:
            drop = {int(p) for p in exclude_pids}
            items = [it for it in items if it[1] not in drop]
            if not items:
                raise ValueError(f"exclude_pids {sorted(drop)} removed every train image")
        self.paths = [p for p, _, _ in items]
        self.pids = [pid for _, pid, _ in items]  # raw
        self.cams = [c for _, _, c in items]
        if self.label_map is not None:
            self.pid_map = {p: self.label_map["pid_to_row"][p] for p in set(self.pids)}
        else:
            self.pid_map = train_pid_map(self.pids, label_order) if split == "train" else None
        self.labels = [self.pid_map[p] for p in self.pids] if self.pid_map else list(self.pids)
        self.num_classes = (self.label_map["n_rows"] if self.label_map is not None else len(self.pid_map)) if self.pid_map else None
        self.label_order = label_order

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = read_image(self.paths[i])
        img = self.transform(img) if self.transform is not None else img
        return img, self.labels[i], self.cams[i], str(self.paths[i])


def check_label_count(ds: VeRiDataset, teacher_num_classes: int) -> None:
    """Raise ValueError if the train class count differs from the teacher's classifier size (labels would be misaligned)."""
    if ds.num_classes != teacher_num_classes:
        if ds.label_map is not None:
            raise ValueError(f"the label map {ds.label_map['path']} has {ds.num_classes} rows but the teacher has {teacher_num_classes} classifier rows: "
                             "it was made for another teacher checkpoint; re-run python -m distill.check_labels --write-map")
        raise ValueError(
            f"train set has {ds.num_classes} identities but the teacher has {teacher_num_classes} classifier rows: the "
            f"pid relabel would be shifted after the missing id. Find the extra / missing pid AND the row order of the teacher with "
            f"`python -m distill.check_labels --data-root {ds.root} --write-map experiments/label_map.json` and set config `data.label_map` to that file; "
            f"or, for the simple cases, drop the pid with VeRiDataset(..., exclude_pids=[<pid>]) / config `data.exclude_pids: [<pid>]` and, if the rows "
            f"follow the numeric pid order, set `data.label_order: numeric` / label_order='numeric'. "
            f"Count the ids on disk with: ls {ds.root}/image_train | cut -d_ -f1 | sort -u | wc -l")
