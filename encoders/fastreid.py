"""FastReID encoder (JDAI-CV/fast-reid, SBS R50-ibn trained on VeRi-776). Use with: --encoder encoders.fastreid:encode

Env: REID_WEIGHTS (required: veri_sbs_R50-ibn.pth), REID_REPO (required: local clone of fast-reid, see
scripts/download_fastreid_veri.sh), REID_DEVICE (cpu|cuda), REID_PREPROC (informational).

The model is built like FastReID's own inference path (demo/predictor.py + DefaultPredictor): get_cfg(), merge
configs/VeRi/sbs_R50-ibn.yml, no ImageNet pretrain download, build_model, load the checkpoint, eval().
The checkpoint is loaded with torch.load + load_state_dict(strict=True) instead of FastReID's Checkpointer, which only
logs missing / unexpected keys; here any mismatch raises.

Preprocessing is FastReID's dataset test transform (fastreid/data/transforms/build.py, the one the zoo metrics were
measured with), NOT common.to_model_batch: BGR -> RGB, PIL bicubic resize (with antialiasing) to SIZE_TEST (256x256),
float32 in 0..255. demo/predictor.py uses cv2.INTER_CUBIC instead, which does not antialias and differs on large crops
(see docs/ENCODERS.md). The model subtracts PIXEL_MEAN and divides by PIXEL_STD itself (in Baseline.preprocess_image),
so nothing is normalised here.
Embedding = the eval-mode output of the head: bottleneck(pool(features)), the BN-neck feature, 2048-d, not L2-normalised.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np

from . import common

MODEL_NAME = "fastreid"
OFFICIAL_CONFIG = "configs/VeRi/sbs_R50-ibn.yml"  # relative to REID_REPO; extends Base-SBS.yml -> Base-bagtricks.yml
INPUT_SIZE = (256, 256)  # (H, W) = SIZE_TEST of the config (checked in _build)
CLASSIFIER_KEY = "heads.classifier.weight"
# The one key of the released checkpoint that the pinned FastReID code has no module for: the step counter of a BatchNorm
# that no longer exists (a scalar, not used in eval). Any other mismatch still raises.
IGNORED_KEYS = ("heads.bnneck.num_batches_tracked",)
EMBEDDING_DIM: int | None = None  # set on the first encode() call


def _stub_apex() -> None:
    """fastreid.utils.checkpoint and fastreid.layers.batch_norm import apex at module level and raise without it; apex is only used for training."""
    try:
        import apex.parallel  # noqa: F401
        return
    except ImportError:
        pass
    import torch

    apex = types.ModuleType("apex")
    parallel = types.ModuleType("apex.parallel")
    parallel.DistributedDataParallel = torch.nn.parallel.DistributedDataParallel
    parallel.SyncBatchNorm = torch.nn.SyncBatchNorm  # only subclassed, never instantiated here (norm is BN)
    apex.parallel = parallel
    sys.modules["apex"] = apex
    sys.modules["apex.parallel"] = parallel


def _load_cfg(repo: Path, device: str, num_classes: int):
    try:
        _stub_apex()
        from fastreid.config import get_cfg
    except ImportError as exc:
        raise ImportError(f"could not import fastreid from REID_REPO={repo}; check the clone and the packages of requirements-models.txt (yacs, termcolor)") from exc
    cfg = get_cfg()
    cfg.merge_from_file(str(repo / OFFICIAL_CONFIG))
    cfg.defrost()
    cfg.MODEL.BACKBONE.PRETRAIN = False  # the full checkpoint is loaded below, no ImageNet download
    cfg.MODEL.DEVICE = device
    cfg.MODEL.HEADS.NUM_CLASSES = num_classes
    cfg.freeze()
    if tuple(cfg.INPUT.SIZE_TEST) != INPUT_SIZE:
        raise ValueError(f"{OFFICIAL_CONFIG} has INPUT.SIZE_TEST={list(cfg.INPUT.SIZE_TEST)}, expected {list(INPUT_SIZE)}")
    return cfg


def build_reference(weights: Path, repo: Path, device: str):
    """(model, cfg) exactly as FastReID builds them for inference."""
    import torch

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    obj = torch.load(weights, map_location=device, weights_only=True)
    if not (isinstance(obj, dict) and isinstance(obj.get("model"), dict)):
        raise ValueError(f"checkpoint {weights} has no 'model' state dict (FastReID checkpoint format)")
    state = {k: v for k, v in obj["model"].items() if k not in IGNORED_KEYS}
    cfg = _load_cfg(repo, device, common.classifier_size(state, CLASSIFIER_KEY))
    from fastreid.modeling.meta_arch import build_model

    model = build_model(cfg)
    model.load_state_dict(state, strict=True)  # raises on any missing or unexpected key
    model.eval()
    return model, cfg


def _build():
    weights = common.weights_path()
    device = common.device_name()
    repo = common.repo_path()
    model, _ = build_reference(weights, repo, device)
    return model, device


def _get_model():
    key = ("fastreid", os.environ.get("REID_WEIGHTS", ""), os.environ.get("REID_REPO", ""), os.environ.get("REID_DEVICE", ""))
    return common.cached(key, _build)


def to_batch(images_bgr) -> np.ndarray:
    """List of BGR uint8 crops -> float32 (N, 3, H, W), RGB, 0..255: FastReID's dataset test transform (Resize, ToTensor)."""
    from PIL import Image

    h, w = INPUT_SIZE
    planes = []
    for img in images_bgr:
        arr = np.asarray(img)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"expected a BGR image (H, W, 3), got shape {arr.shape}")
        rgb = np.ascontiguousarray(arr[:, :, ::-1])
        planes.append(np.asarray(Image.fromarray(rgb).resize((w, h), Image.BICUBIC), dtype=np.float32).transpose(2, 0, 1))
    return np.stack(planes) if planes else np.zeros((0, 3, h, w), dtype=np.float32)


def encode(images):
    global EMBEDDING_DIM
    model, device = _get_model()
    batch = to_batch(images)
    if len(batch) == 0:
        return np.zeros((0, EMBEDDING_DIM or 0), dtype=np.float32)
    out = common.forward_features(model, batch, device)  # the model normalises with its own PIXEL_MEAN / PIXEL_STD
    EMBEDDING_DIM = int(out.shape[1])
    return out
