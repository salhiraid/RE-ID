"""Test helpers: a tiny fake VeRi tree and a stub teacher with the interface of distill.teacher.Teacher.

Command line (a fake tree with N train identities, e.g. exactly 575 like the released teacher, to try `python -m distill.train` with the
real teacher on CPU; see docs/DISTILLATION.md section 9):
    python -m distill.tests.helpers --fake-veri /tmp/fake_veri --pids 575 [--per-cam 1]
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from distill.data import train_pid_map

TRAIN_PIDS = [2, 10, 100, 33, 5, 7]  # FastReID (string) order: 10, 100, 2, 33, 5, 7 -> labels 0..5
QUERY_PIDS = [2, 5, 7, 900]  # 900 is not in train
CAMS = (1, 2, 3)
NUM_CLASSES = len(TRAIN_PIDS)
LABELS = train_pid_map(TRAIN_PIDS)


def colour(pid: int) -> tuple[int, int, int]:
    """Solid colour per pid; red = 20 * train label + 10 (130 for a pid unseen in train): StubTeacher reads it back."""
    return (20 * LABELS.get(pid, NUM_CLASSES) + 10, 100, 60)


def _write(path: Path, pid: int, rng) -> None:
    arr = np.clip(np.array(colour(pid), dtype=np.int16) + rng.integers(-2, 3, size=(48, 40, 3)), 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path, quality=95)


def make_fake_veri(root, per_cam: int = 2, seed: int = 0, num_train_pids: int | None = None) -> Path:
    """root/image_train|image_query|image_test with tiny jpgs, pids as above, cams 1..3, and "-1_c001" junk files.
    num_train_pids: train pids 1..N instead of TRAIN_PIDS (query / test keep QUERY_PIDS: the colour of a pid not in TRAIN_PIDS is the "unseen" one)."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    train_pids = TRAIN_PIDS if num_train_pids is None else list(range(1, num_train_pids + 1))
    for split, pids, n in (("image_train", train_pids, per_cam), ("image_query", QUERY_PIDS, 1), ("image_test", QUERY_PIDS, per_cam)):
        (root / split).mkdir(parents=True, exist_ok=True)
        for pid in pids:
            for cam in CAMS:
                for j in range(n):
                    _write(root / split / f"{pid:04d}_c{cam:03d}_{1000 * cam + j:08d}_0.jpg", pid, rng)
    if num_train_pids is None:  # the real VeRi has no junk files: a tree with N pids has exactly N ids on disk
        for split in ("image_train", "image_test"):
            _write(root / split / "-1_c001_00000001_0.jpg", 2, rng)
    return root


class StubTeacher(nn.Module):
    """Same interface as Teacher (feat_dim, num_classes, scale, forward -> (feat, logits)), no weights: the feature is a
    fixed random projection of the channel means; the logits peak at the class whose colour (20 * c + 10 in red) matches."""

    def __init__(self, feat_dim: int = 32, num_classes: int = NUM_CLASSES, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("proj", torch.randn(3, feat_dim, generator=g))
        self.feat_dim, self.num_classes, self.scale = feat_dim, num_classes, 64.0

    def train(self, mode: bool = True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, x):
        m = x.mean(dim=(2, 3))
        feat = m @ self.proj
        centres = 20.0 * torch.arange(self.num_classes) + 10.0
        return feat, -(m[:, :1] - centres[None, :]).abs()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(prog="python -m distill.tests.helpers", description="write a fake VeRi tree")
    ap.add_argument("--fake-veri", required=True, metavar="DIR")
    ap.add_argument("--pids", type=int, default=None, help="number of train identities (default: the 6 of the unit tests)")
    ap.add_argument("--per-cam", type=int, default=2, help="images per identity and camera (3 cameras)")
    a = ap.parse_args()
    root = make_fake_veri(a.fake_veri, a.per_cam, num_train_pids=a.pids)
    print(f"fake VeRi tree in {root}: {len(list((root / 'image_train').glob('*.jpg')))} train, "
          f"{len(list((root / 'image_query').glob('*.jpg')))} query, {len(list((root / 'image_test').glob('*.jpg')))} test images")
