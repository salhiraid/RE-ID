"""Frozen FastReID teacher (SBS R50-ibn, VeRi-776) for distillation.

    teacher = build_teacher()                  # REID_WEIGHTS / REID_REPO env, or build_teacher(weights, repo, device)
    feat, logits = teacher(x)                  # x: float (N, 3, 256, 256), RGB, 0..255 (teacher normalises itself)
    # feat (N, 2048): the head's eval output, BN-neck feature, not L2-normalised
    # logits (N, 575): scale * cos(feat, classifier rows), no margin

Logits formula (what the pinned head computes for `pred_class_logits` in its training branch,
fastreid/modeling/heads/embedding_head.py, commit 41c3d6f; the eval branch returns only the feature):
    logits = s * F.linear(F.normalize(bn_feat), F.normalize(classifier.weight)),  s = cfg.MODEL.HEADS.SCALE = 64
This is the CircleSoftmax similarity WITHOUT its margin transform (alpha_p / alpha_n, m = 0.35), which is only used for the
training cross-entropy (`cls_outputs`) and needs targets. The 575 classifier rows follow the FastReID pid relabel
(distill.data.train_pid_map).

The wrapper is always in eval mode (train() is a no-op), has no gradients, and does not modify its input
(FastReID's preprocess_image normalises in place, so the input is cloned).
`id_sanity(teacher, dataset, n)` = teacher top-1 on train images: a guard against a wrong label map.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from encoders import common, fastreid


class Teacher(nn.Module):
    """Wraps a FastReID Baseline model (eval mode). Any module with the same attributes works (tests use a stub)."""

    def __init__(self, model: nn.Module, scale: float):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        self.scale = float(scale)
        weight = model.heads.classifier.weight
        self.num_classes, self.feat_dim = int(weight.shape[0]), int(weight.shape[1])

    def train(self, mode: bool = True):  # always eval: BN statistics must not move
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor):
        device = self.model.pixel_mean.device
        feat = self.model(x.detach().to(device).clone())
        w = self.model.heads.classifier.weight
        logits = self.scale * F.linear(F.normalize(feat), F.normalize(w))
        return feat, logits


def build_teacher(weights=None, repo=None, device: str = "cpu") -> Teacher:
    """Build via encoders.fastreid.build_reference (strict checkpoint load). weights / repo default to REID_WEIGHTS / REID_REPO."""
    weights = weights if weights is not None else common.weights_path()
    repo = repo if repo is not None else common.repo_path()
    from pathlib import Path

    model, cfg = fastreid.build_reference(Path(weights), Path(repo), device)
    return Teacher(model, cfg.MODEL.HEADS.SCALE).to(device)


def build_teacher_cli(device: str = "cpu") -> Teacher:
    """build_teacher from the environment for the command line tools: a missing REID_WEIGHTS / REID_REPO ends with a message that names them."""
    try:
        return build_teacher(device=device)
    except (RuntimeError, FileNotFoundError) as exc:
        if "out of memory" in str(exc).lower():  # a busy GPU is not a missing environment variable
            raise SystemExit(f"cannot build the teacher: {exc}\nThe GPU is full. Look at `nvidia-smi`, pick a free one with "
                             "CUDA_VISIBLE_DEVICES=<n> (spelled exactly like that) and use --device cuda, or run with --device cpu.") from exc
        raise SystemExit(f"cannot build the teacher: {exc}\nSet the teacher environment, e.g.\n  export REID_WEIGHTS=$PWD/models/veri_sbs_R50-ibn.pth "
                         "REID_REPO=$PWD/external/fast-reid REID_DEVICE=cuda\n(scripts/download_fastreid_veri.sh fetches both).") from exc


@torch.no_grad()
def id_sanity(teacher, dataset, n: int = 256, batch: int = 32, device: str | None = None) -> float:
    """Teacher top-1 accuracy (argmax of its logits == the dataset's class label) on n evenly spaced images of a train
    dataset built with the eval transform. About 0.95+ on the real VeRi train set; near 1/575 means the label map is wrong."""
    idx = np.unique(np.linspace(0, len(dataset) - 1, min(n, len(dataset))).astype(int))
    hits = 0
    for start in range(0, len(idx), batch):
        items = [dataset[int(i)] for i in idx[start:start + batch]]
        x = torch.stack([it[0] for it in items])
        y = torch.tensor([it[1] for it in items])
        _, logits = teacher(x.to(device) if device else x)
        hits += int((logits.argmax(1).cpu() == y).sum())
    return hits / len(idx)
