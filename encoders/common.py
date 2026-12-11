"""Shared helpers for the encoders used by reid_eval_kit/export_templates.py (--encoder encoders.<name>:encode).

Configuration comes from environment variables (see docs/ENCODERS.md):
  REID_WEIGHTS  path to the checkpoint (required)
  REID_DEVICE   cpu (default) or cuda
  REID_REPO     path to a local clone of the official repository (transreid, clipreid only)
  REID_PREPROC  informational, written to the manifest; does not change the crop
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

INPUT_HW: tuple[int, int] = (256, 128)  # (H, W) shared by the three encoders
_CACHE: dict[Any, Any] = {}


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"environment variable {name} is not set; set {name} to the value described in docs/ENCODERS.md")
    return value


def weights_path() -> Path:
    path = Path(require_env("REID_WEIGHTS"))
    if not path.is_file():
        raise FileNotFoundError(f"REID_WEIGHTS points to a file that does not exist: {path}")
    return path


def device_name() -> str:
    dev = os.environ.get("REID_DEVICE", "").strip().lower() or "cpu"
    if dev not in ("cpu", "cuda"):
        raise ValueError(f"REID_DEVICE must be 'cpu' or 'cuda', got {dev!r}")
    if dev == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("REID_DEVICE=cuda but torch.cuda.is_available() is False; set REID_DEVICE=cpu or fix the CUDA install")
    return dev


def repo_path() -> Path:
    path = Path(require_env("REID_REPO"))
    if not path.is_dir():
        raise FileNotFoundError(f"REID_REPO points to a folder that does not exist: {path}")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


def preproc_label() -> str:
    return os.environ.get("REID_PREPROC", "").strip() or "unspecified"


def cached(key: Any, builder: Callable[[], Any]) -> Any:
    """Build once per key (the model), then reuse. The only state kept between calls."""
    if key not in _CACHE:
        _CACHE[key] = builder()
    return _CACHE[key]


def to_model_batch(images_bgr: Sequence[np.ndarray], size_hw: tuple[int, int], mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """List of BGR uint8 crops (H, W, 3) -> normalised float32 batch (N, 3, H, W) in RGB order.

    Resize is PIL bicubic to (W, H), the same as the official test transforms (aspect ratio is not kept).
    The crop itself (letterbox / unpad_stretch) is already done by the exporter.
    """
    h, w = size_hw
    if len(images_bgr) == 0:
        return np.zeros((0, 3, h, w), dtype=np.float32)
    planes = []
    for img in images_bgr:
        arr = np.asarray(img)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"expected a BGR image (H, W, 3), got shape {arr.shape}")
        rgb = np.ascontiguousarray(arr[:, :, ::-1])
        resized = np.asarray(Image.fromarray(rgb).resize((w, h), Image.BICUBIC), dtype=np.float32) / 255.0
        planes.append(resized.transpose(2, 0, 1))
    batch = np.stack(planes).astype(np.float32)
    mean_a = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    std_a = np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)
    return ((batch - mean_a) / std_a).astype(np.float32)


def load_state_dict(path: Path, device: str = "cpu") -> dict[str, Any]:
    import torch

    obj = torch.load(path, map_location=device, weights_only=True)
    if isinstance(obj, dict) and isinstance(obj.get("state_dict"), dict):
        obj = obj["state_dict"]
    if not isinstance(obj, dict):
        raise ValueError(f"checkpoint {path} does not contain a state dict")
    return {(k[len("module."):] if k.startswith("module.") else k): v for k, v in obj.items()}


def classifier_size(state: dict[str, Any], key: str = "classifier.weight") -> int:
    if key not in state:
        raise KeyError(f"checkpoint has no '{key}'; cannot infer the number of classes for the model constructor")
    return int(state[key].shape[0])


def forward_features(model: Any, batch: np.ndarray, device: str, **model_kwargs: Any) -> np.ndarray:
    import torch

    with torch.no_grad():
        feat = model(torch.from_numpy(batch).to(device), **model_kwargs)
    if isinstance(feat, (tuple, list)):
        raise ValueError("model returned a tuple; the encoder expects one feature tensor (check the official forward / eval output)")
    arr = feat.detach().float().cpu().numpy()
    if arr.ndim != 2:
        raise ValueError(f"expected features of shape (N, D), got {arr.shape}")
    return arr.astype(np.float32, copy=False)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(out_dir: Path | str, model_name: str, preproc_mode: str, checkpoint_path: Path | str,
                   sha256: str | None = None, *, embedding_dim: int | None = None, input_size: tuple[int, int] = INPUT_HW,
                   normalisation: dict[str, Any] | None = None, device: str | None = None) -> Path:
    """Write <out_dir>/manifest.json. split_sha256 is null: the caller fills it with the split file's sha256.

    sha256 is the checkpoint sha256; if omitted it is computed here (streamed). Note: export_templates.py also
    writes manifest.json into the same folder at the end of each mode and overwrites this file (see docs/ENCODERS.md).
    """
    try:
        import torch

        torch_version: str | None = torch.__version__
    except ImportError:
        torch_version = None
    checkpoint = Path(checkpoint_path)
    manifest = {
        "model_name": model_name,
        "preproc_mode": preproc_mode,
        "split_sha256": None,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256 if sha256 is not None else sha256_file(checkpoint),
        "embedding_dim": embedding_dim,
        "input_size": list(input_size),
        "normalisation": normalisation,
        "device": device,
        "torch": torch_version,
        "created": dt.date.today().isoformat(),
        "preproc_env": preproc_label(),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return path
