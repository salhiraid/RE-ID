"""TransReID encoder (official repository, ViT backbone). Use with: --encoder encoders.transreid:encode

Env: REID_WEIGHTS (required), REID_REPO (required: local clone of the official repository, no cloning is done here),
REID_DEVICE (cpu|cuda), REID_PREPROC (informational).

Zero-shot pass: SIE camera/view embeddings are switched OFF (MODEL.SIE_CAMERA / MODEL.SIE_VIEW = False).
Embedding = the global feature the model returns in eval mode.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import common

MODEL_NAME = "transreid"
INPUT_SIZE = (256, 256)  # (H, W): the VeRi checkpoints were trained at 256x256 (decided by the user)
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)
# VeRi-776 config named in the official README (evaluation example). Relative to REID_REPO.
OFFICIAL_CONFIG = "configs/VeRi/vit_transreid_stride.yml"
EMBEDDING_DIM: int | None = None  # set on the first encode() call


def _load_cfg(repo: Path):
    try:
        from config import cfg as default_cfg  # official repository package
    except ImportError as exc:
        raise ImportError(f"could not import the official 'config' package from REID_REPO={repo} (it needs yacs, which is not installed here)") from exc
    cfg = default_cfg.clone()
    cfg.merge_from_file(str(repo / OFFICIAL_CONFIG))
    cfg.defrost()
    cfg.MODEL.SIE_CAMERA = True  # the VeRi checkpoint has base.sie_embed: SIE is built on, every crop gets camera 0 and view 0
    cfg.MODEL.SIE_VIEW = False
    cfg.INPUT.SIZE_TRAIN = list(INPUT_SIZE)  # match the 256x256 input of this encoder
    cfg.INPUT.SIZE_TEST = list(INPUT_SIZE)
    cfg.MODEL.PRETRAIN_CHOICE = "self"  # do not load the ImageNet pretrain path; the full checkpoint is loaded below
    cfg.freeze()
    return cfg


def _build():
    weights = common.weights_path()
    device = common.device_name()
    repo = common.repo_path()
    try:
        from model.make_model import make_model  # official repository module
    except ImportError as exc:
        raise ImportError(f"could not import model.make_model from REID_REPO={repo}; check that it is the official TransReID repository") from exc
    cfg = _load_cfg(repo)
    state = common.load_state_dict(weights, device)
    # SIE table size comes from the checkpoint (160 rows here); view_num 1, so the index is camera 0 * 1 + view 0
    sie_rows = int(state["base.sie_embed"].shape[0]) if "base.sie_embed" in state else 1
    model = make_model(cfg, num_class=common.classifier_size(state), camera_num=sie_rows, view_num=1)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return model, device


def _get_model():
    key = ("transreid", os.environ.get("REID_WEIGHTS", ""), os.environ.get("REID_REPO", ""), os.environ.get("REID_DEVICE", ""))
    return common.cached(key, _build)


def encode(images):
    global EMBEDDING_DIM
    model, device = _get_model()
    batch = common.to_model_batch(images, INPUT_SIZE, MEAN, STD)
    if len(batch) == 0:
        return np.zeros((0, EMBEDDING_DIM or 0), dtype=np.float32)
    import torch

    zeros = torch.zeros(len(batch), dtype=torch.long, device=device)  # one camera and one view for every crop (zero-shot SIE, label 0)
    out = common.forward_features(model, batch, device, cam_label=zeros, view_label=zeros)
    EMBEDDING_DIM = int(out.shape[1])
    return out
