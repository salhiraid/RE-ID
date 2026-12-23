"""Student models and their checkpoints.

    student = build_student({"backbone": "osnet_x0_25", "student_input": [128, 128], "num_classes": 575})
    out = student(x)                 # x: float (N, 3, 256, 256) RGB 0..255 -> {"feat": (N, D_s), "logits": (N, C), "proj": (N, 2048)}
    student({..., "embed_dim": 128}) # D_s = 128 (1..256) whatever the backbone width; teacher stays 2048-d (see below)
    out = student(x, train=False)    # {"feat": ...} only (no heads)
    feat = student.encode(x)         # the deployed feature (N, D_s), BN-neck output, NOT L2-normalised (call student.eval() first)

D_s (feat_dim) = `embed_dim` when it is set, else the backbone channel width C: for torchreid OSNets the conv5 width (128 for
x0.25, 256 for x0.5), not torchreid's 512-d fc output (the fc and classifier of torchreid are deleted).

Pipeline inside the module: x/255 -> ImageNet mean/std -> F.interpolate(bicubic, antialias) to student_input (skipped when
equal to x's size) -> backbone feature map -> global average pool -> [embedding Linear(C, embed_dim, no bias), only when
embed_dim is set and != C] -> BatchNorm1d neck at D_s (bias frozen, as FastReID's bnneck) = feat. Training-only heads on feat:
classifier Linear(D_s, num_classes, no bias) (ID / logit losses) and projector Linear(D_s, teacher_dim) (embedding
distillation, so D_s may differ from the teacher's 2048). The embedding layer IS deployed (count_params["deploy"]).

student_config keys (all serialisable, stored in checkpoints):
    backbone        torchreid name (osnet_x0_25, osnet_x0_5, ...), timm name (resnet18, mobilenetv3_large_100, efficientnet_b0, ...)
                    or torchvision name (resnet18, mobilenet_v3_large, efficientnet_b0, ...) see `source`
    source          "auto" (osnet* -> torchreid, else timm) | "torchreid" | "timm" | "torchvision"
    pretrained      ImageNet weights (downloads). Never needed to load a checkpoint: load_student forces False
    student_input   [H, W] fed to the backbone, default [256, 128]
    embed_dim       null = the backbone width C; else the size of the deployed feature, 1..256 (more needs allow_large_embed)
    allow_large_embed  true lifts the 256 cap on embed_dim (default false)
    num_classes     575 for VeRi (teacher classifier size)
    teacher_dim     2048
    cls_scale       0 = plain linear classifier; s > 0 = s * cos(feat, W) (cosine classifier like the teacher's logits)

Checkpoint format (save_student / load_student): {"student_config": dict, "state_dict": ..., "epoch": int, "metrics": dict}.
"""
from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

DEFAULTS = {"backbone": "osnet_x0_25", "source": "auto", "pretrained": False, "student_input": [256, 128],
            "embed_dim": None, "allow_large_embed": False, "num_classes": 575, "teacher_dim": 2048, "cls_scale": 0}
MAX_EMBED_DIM = 256
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def check_embed_dim(embed_dim, allow_large: bool = False) -> None:
    """ValueError unless embed_dim is None or an int in 1..256 (any int >= 1 when allow_large)."""
    if embed_dim is None:
        return
    if isinstance(embed_dim, bool) or not isinstance(embed_dim, int) or embed_dim < 1:
        raise ValueError(f"student.embed_dim must be null or an integer >= 1, got {embed_dim!r}")
    if embed_dim > MAX_EMBED_DIM and not allow_large:
        raise ValueError(f"student.embed_dim {embed_dim} is above the maximum of {MAX_EMBED_DIM} (the deployed feature is meant to be small); "
                         "use embed_dim 128 or 256, or set student.allow_large_embed: true to override on purpose")


def _make_backbone(name: str, source: str, pretrained: bool) -> nn.Module:
    """-> module mapping (N, 3, H, W) to a feature map (N, C, h, w)."""
    if source == "auto":
        source = "torchreid" if name.startswith("osnet") else "timm"
    if source == "torchreid":
        import torchreid

        net = torchreid.models.build_model(name=name, num_classes=1, loss="softmax", pretrained=pretrained)
        net.fc = net.classifier = nn.Identity()  # unused by featuremaps: keep them out of params and state_dict
        return _Call(net, net.featuremaps)
    if source == "timm":
        import timm

        net = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="")
        return _Call(net, net.forward_features)
    if source == "torchvision":
        import torchvision

        net = getattr(torchvision.models, name)(weights="DEFAULT" if pretrained else None)
        return net.features if hasattr(net, "features") else nn.Sequential(*list(net.children())[:-2])  # resnets: drop avgpool, fc
    raise ValueError(f"source must be auto | torchreid | timm | torchvision, got {source!r}")


class _Call(nn.Module):
    """Registers `net` (so its parameters are ours) and calls one of its methods as forward."""

    def __init__(self, net: nn.Module, fn):
        super().__init__()
        self.net, self._fn = net, fn.__name__

    def forward(self, x):
        return getattr(self.net, self._fn)(x)


class Student(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        unknown = set(cfg) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown student keys {sorted(unknown)}; allowed: {sorted(DEFAULTS)}")
        cfg = {**DEFAULTS, **cfg}
        cfg["student_input"] = [int(v) for v in cfg["student_input"]]
        check_embed_dim(cfg["embed_dim"], cfg["allow_large_embed"])
        self.student_config = cfg
        self.backbone = _make_backbone(cfg["backbone"], cfg["source"], cfg["pretrained"])
        was_training = self.backbone.training
        with torch.no_grad():  # probe the channel count (timm mobilenetv3 pre-head width != num_features, etc.)
            channels = self.backbone.eval()(torch.zeros(1, 3, 64, 64)).shape[1]
        self.backbone.train(was_training)
        self.backbone_dim = int(channels)
        e = cfg["embed_dim"]
        self.feat_dim = self.backbone_dim if e is None else int(e)  # the deployed feature size D_s
        if self.feat_dim > self.backbone_dim:
            logging.getLogger(__name__).warning(
                "embed_dim %d is larger than the %s feature width %d: the embedding is a linear map of a %d-d vector, so its rank is at most %d "
                "(extra dimensions carry no information). Use a wider backbone (osnet_x0_5, resnet18, mobilenetv3, efficientnet_b0) or embed_dim <= %d.",
                self.feat_dim, cfg["backbone"], self.backbone_dim, self.backbone_dim, self.backbone_dim, self.backbone_dim)
        self.embed = nn.Identity() if self.feat_dim == self.backbone_dim else nn.Linear(self.backbone_dim, self.feat_dim, bias=False)
        self.neck = nn.BatchNorm1d(self.feat_dim)
        self.neck.bias.requires_grad_(False)
        self.classifier = nn.Linear(self.feat_dim, cfg["num_classes"], bias=False)
        self.projector = nn.Linear(self.feat_dim, cfg["teacher_dim"])
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) * 255, persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) * 255, persistent=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        size = tuple(self.student_config["student_input"])
        if tuple(x.shape[-2:]) != size:
            x = F.interpolate(x, size=size, mode="bicubic", antialias=True, align_corners=False)
        return self.neck(self.embed(self.backbone(x).mean(dim=(2, 3))))

    def forward(self, x: torch.Tensor, train: bool = True) -> dict:
        feat = self.encode(x)
        if not train:
            return {"feat": feat}
        s = self.student_config["cls_scale"]
        if s > 0:
            logits = s * F.linear(F.normalize(feat), F.normalize(self.classifier.weight))
        else:
            logits = self.classifier(feat)
        return {"feat": feat, "logits": logits, "proj": self.projector(feat)}


def build_student(cfg: dict) -> Student:
    return Student(cfg)


def count_params(model: Student) -> dict:
    """{"total": all parameters, "deploy": backbone + embedding layer + neck (what encode() uses; classifier and projector are training only)}."""
    n = lambda *mods: sum(p.numel() for m in mods for p in m.parameters())  # noqa: E731
    return {"total": n(model), "deploy": n(model.backbone, model.embed, model.neck)}


def _plain(obj):
    """numpy scalars / arrays / tuples -> python float, int, list (torch.load(weights_only=True) accepts only plain types)."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _plain(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_student(path, model: Student, epoch: int = 0, metrics: dict | None = None) -> None:
    torch.save({"student_config": _plain(model.student_config), "state_dict": model.state_dict(), "epoch": int(epoch), "metrics": _plain(dict(metrics or {}))}, path)


def load_student(path, device: str = "cpu") -> tuple[Student, dict]:
    """-> (student in eval mode on device, the checkpoint dict). Never downloads pretrained weights."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    missing = {"student_config", "state_dict", "epoch", "metrics"} - set(ckpt)
    if missing:
        raise ValueError(f"{path}: not a student checkpoint, missing {sorted(missing)}")
    model = build_student({**ckpt["student_config"], "pretrained": False})
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.to(device).eval(), ckpt
