"""OSNet encoder (torchreid). Use with: --encoder encoders.osnet:encode

Env: REID_WEIGHTS (required), REID_DEVICE (cpu|cuda), REID_PREPROC (informational).
Needs the 'torchreid' package (not in requirements.txt; not installed by this study).
Embedding = the model's eval-mode output (the feature before the classifier).
"""
from __future__ import annotations

import os

import numpy as np

from . import common

MODEL_NAME = "osnet"
ARCH = "osnet_x1_0"
INPUT_SIZE = common.INPUT_HW  # (256, 128)
MEAN = (0.485, 0.456, 0.406)  # ImageNet
STD = (0.229, 0.224, 0.225)
EMBEDDING_DIM: int | None = None  # set on the first encode() call


def _build():
    weights = common.weights_path()
    device = common.device_name()
    try:
        import torchreid
    except ImportError as exc:
        raise ImportError("the 'torchreid' package is required by the osnet encoder and is not installed (install it yourself; it is not in requirements.txt)") from exc
    state = common.load_state_dict(weights, device)
    num_classes = common.classifier_size(state)
    model = torchreid.models.build_model(name=ARCH, num_classes=num_classes, loss="softmax", pretrained=False)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return model, device


def _get_model():
    key = ("osnet", os.environ.get("REID_WEIGHTS", ""), os.environ.get("REID_DEVICE", ""))
    return common.cached(key, _build)


def encode(images):
    global EMBEDDING_DIM
    model, device = _get_model()
    batch = common.to_model_batch(images, INPUT_SIZE, MEAN, STD)
    if len(batch) == 0:
        return np.zeros((0, EMBEDDING_DIM or 0), dtype=np.float32)
    out = common.forward_features(model, batch, device)
    EMBEDDING_DIM = int(out.shape[1])
    return out
