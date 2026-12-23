"""Distilled student encoder (distill/ package). Use with: --encoder encoders.student:encode

Env: REID_WEIGHTS (required: a student checkpoint written by distill.train, e.g. experiments/<id>/best.pth),
REID_DEVICE (cpu|cuda), REID_PREPROC (informational). No REID_REPO: the student config (backbone, input size, ...) is stored in
the checkpoint and read by distill.models.load_student; nothing is downloaded.

Preprocessing is identical to distillation training and distill.eval_veri: BGR -> RGB, PIL bicubic stretch resize to 256x256
(the teacher size, encoders.fastreid.to_batch), float32 0..255. Student.encode then normalises and resizes (bicubic, antialias)
to the student's own input size inside the model. Embedding = the student's BN-neck feature (D_s, not L2-normalised). D_s is the
student's `embed_dim` (128 or 256 in the embedding-size study) or, when that is not set, the backbone width (osnet_x0_25: 128);
EMBEDDING_DIM is read from the checkpoint on the first call, so an empty input gives (0, D_s) too.
"""
from __future__ import annotations

import os

import numpy as np

from . import common, fastreid

MODEL_NAME = "student"
INPUT_SIZE = fastreid.INPUT_SIZE  # (256, 256): size of the crops fed to the model; the student size is in the checkpoint
EMBEDDING_DIM: int | None = None  # D_s of the loaded checkpoint, set on the first encode() call


def _build():
    from distill.models import load_student

    weights = common.weights_path()
    device = common.device_name()
    model, _ = load_student(weights, device)
    return model, device


def _get_model():
    key = ("student", os.environ.get("REID_WEIGHTS", ""), os.environ.get("REID_DEVICE", ""))
    return common.cached(key, _build)


def encode(images):
    global EMBEDDING_DIM
    model, device = _get_model()
    EMBEDDING_DIM = int(model.feat_dim)
    batch = fastreid.to_batch(images)  # same pixels as the teacher / eval path
    if len(batch) == 0:
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    out = common.forward_features(model.encode, batch, device)
    return out
