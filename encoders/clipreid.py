"""CLIP-ReID encoder (official repository, CLIP ViT-B/16 backbone). Use with: --encoder encoders.clipreid:encode

Env: REID_WEIGHTS (required), REID_REPO (required: local clone of the official repository, no cloning is done here),
REID_DEVICE (cpu|cuda), REID_PREPROC (informational).

OPEN QUESTION (not resolved here): the official README lists no VeRi-776 config (only configs/person/...).
OFFICIAL_CONFIG is therefore None and encode() raises until the config to use is decided.
Embedding = the image feature the model returns in eval mode.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import common

MODEL_NAME = "clipreid"
INPUT_SIZE = (256, 256)  # (H, W): the VeRi checkpoints were trained at 256x256 (decided by the user)
MEAN = (0.48145466, 0.4578275, 0.40821073)  # CLIP
STD = (0.26862954, 0.26130258, 0.27577711)
OFFICIAL_CONFIG: str | None = "configs/veri/cnn_prom.yml"  # CNN checkpoint (has prompt_learner keys); relative to REID_REPO
EMBEDDING_DIM: int | None = None  # set on the first encode() call


def _load_cfg(repo: Path):
    if OFFICIAL_CONFIG is None:
        raise RuntimeError("clipreid: no config is selected yet (OFFICIAL_CONFIG is None in encoders/clipreid.py); the README of the official repository lists no VeRi-776 config")
    try:
        from config import cfg as default_cfg  # official repository package
    except ImportError as exc:
        raise ImportError(f"could not import the official 'config' package from REID_REPO={repo} (it needs yacs, which is not installed here)") from exc
    cfg = default_cfg.clone()
    # the official yaml can have empty sections (a commented-out DATASETS reads as None): drop them before merging
    import yaml
    from yacs.config import CfgNode
    with open(repo / OFFICIAL_CONFIG, encoding="utf-8") as f:
        data = {k: v for k, v in (yaml.safe_load(f) or {}).items() if v is not None}
    cfg.merge_from_other_cfg(CfgNode(data))
    cfg.defrost()
    cfg.MODEL.SIE_CAMERA = False  # zero-shot pass: SIE off
    cfg.MODEL.SIE_VIEW = False
    cfg.INPUT.SIZE_TRAIN = list(INPUT_SIZE)
    cfg.INPUT.SIZE_TEST = list(INPUT_SIZE)
    cfg.MODEL.PRETRAIN_CHOICE = "self"  # do not load the pretrain path in the constructor; the full checkpoint is loaded below
    cfg.freeze()
    return cfg


def _build():
    weights = common.weights_path()
    device = common.device_name()
    repo = common.repo_path()
    try:
        from model.make_model_clipreid import make_model  # official repository module (assumed name, unverified)
    except ImportError as exc:
        raise ImportError(f"could not import model.make_model_clipreid from REID_REPO={repo}; check that it is the official CLIP-ReID repository") from exc
    cfg = _load_cfg(repo)
    state = common.load_state_dict(weights, device)
    model = make_model(cfg, num_class=common.classifier_size(state), camera_num=1, view_num=1)  # camera/view counts unused: SIE off
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return model, device


def _get_model():
    key = ("clipreid", os.environ.get("REID_WEIGHTS", ""), os.environ.get("REID_REPO", ""), os.environ.get("REID_DEVICE", ""))
    return common.cached(key, _build)


def encode(images):
    global EMBEDDING_DIM
    model, device = _get_model()
    batch = common.to_model_batch(images, INPUT_SIZE, MEAN, STD)
    if len(batch) == 0:
        return np.zeros((0, EMBEDDING_DIM or 0), dtype=np.float32)
    out = common.forward_features(model, batch, device, cam_label=None, view_label=None)
    EMBEDDING_DIM = int(out.shape[1])
    return out
