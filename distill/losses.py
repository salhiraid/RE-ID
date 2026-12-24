"""Distillation and hard-label losses. All functions return a scalar tensor; teacher tensors are treated as constants.

    loss = DistillLoss({"weights": {"embed": 1, "relation": 1, "logit": 0.5, "id": 1, "triplet": 1}, ...params...})
    total, parts = loss(out, labels, t_feat, t_logits)      # out = Student output dict (feat, logits, proj)
    # parts: {"embed": float, ..., "total": float}, only the terms with weight > 0

Terms:
  embed     1 - cos(proj, t_feat), mean over the batch; kind "l2": squared distance of the L2-normalised vectors
  relation  batch cosine-similarity matrices of student feat vs teacher feat, diagonal excluded; kind "kl": row-wise
            KL(softmax(S_t / T) || softmax(S_s / T)), batchmean; kind "mse": mean squared difference
  logit     T^2 * KL(softmax(t_logits / T) || softmax(s_logits / T)), batchmean
  id        cross entropy with label smoothing eps; smoothing "fastreid" (default): target 1 - eps, eps / (C - 1) on every
            other class (fastreid/modeling/losses/cross_entroy_loss.py); "torch": (1 - eps) * onehot + eps / C
All terms are computed in float32 (inputs are cast), so fp16 / bf16 autocast cannot underflow the triplet distance clamp.
  triplet   batch-hard (hardest positive / hardest negative per anchor, Euclidean); hinge with `margin`, or softplus
            (soft margin, FastReID's choice for margin 0) when triplet_soft; features L2-normalised if triplet_norm.
            Anchors without a positive or without a negative in the batch are ignored.

  circle    circle loss on cosine similarities (Sun et al., 2020): unlike the triplet loss, which only orders the pairs of one anchor, it pulls
            all positives above and all negatives below fixed values, which suits one global tracker threshold

Internal images (labels >= internal_from, logits in out["logits_int"]) have their own classifier: their ID loss is a softmax over the internal
vehicles only, and they are left out of the logit term (the teacher's classes are VeRi vehicles). All other terms use the whole batch.
relation_fix: the teacher finds look-alikes too similar. Where a pair of DIFFERENT vehicles is at least as similar for the teacher as the
anchor's least similar positive, the labels prove the teacher wrong, and the pair is left out of the relation term instead of being copied.

Config keys (DEFAULTS): weights {embed, relation, logit, id, triplet, circle} (missing / 0 = off, term not computed, not in parts),
embed_kind, relation_kind, relation_temp, relation_fix, logit_temp, label_smoothing, smoothing, triplet_margin, triplet_soft, triplet_norm,
circle_margin, circle_scale.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

TERMS = ("embed", "relation", "logit", "id", "triplet", "circle")
DEFAULTS = {"weights": {}, "embed_kind": "cosine", "relation_kind": "kl", "relation_temp": 0.1, "relation_fix": False, "logit_temp": 4.0,
            "label_smoothing": 0.1, "smoothing": "fastreid", "triplet_margin": 0.3, "triplet_soft": False, "triplet_norm": True,
            "circle_margin": 0.25, "circle_scale": 64.0}


def embed_loss(proj: torch.Tensor, t_feat: torch.Tensor, kind: str = "cosine") -> torch.Tensor:
    proj, t_feat = proj.float(), t_feat.detach().float()
    if kind == "cosine":
        return (1 - F.cosine_similarity(proj, t_feat, dim=1)).mean()
    if kind == "l2":
        return (F.normalize(proj) - F.normalize(t_feat)).pow(2).sum(1).mean()
    raise ValueError(f"embed kind must be cosine | l2, got {kind!r}")


def _offdiag(m: torch.Tensor) -> torch.Tensor:
    n = m.shape[0]
    return m[~torch.eye(n, dtype=torch.bool, device=m.device)].view(n, n - 1)


def teacher_errors(t: torch.Tensor, same: torch.Tensor) -> torch.Tensor:
    """(N, N-1) bool: different vehicles that the teacher finds at least as similar as the anchor's least similar positive."""
    worst = t.masked_fill(~same, float("inf")).min(1, keepdim=True).values  # inf without a positive: nothing is masked
    return ~same & (t >= worst)


def relation_loss(feat: torch.Tensor, t_feat: torch.Tensor, kind: str = "kl", temp: float = 0.1, labels: torch.Tensor | None = None) -> torch.Tensor:
    """labels given = relation_fix: pairs on which the teacher contradicts the labels are ignored."""
    s_f, t_f = F.normalize(feat.float()), F.normalize(t_feat.detach().float())
    s, t = _offdiag(s_f @ s_f.T), _offdiag(t_f @ t_f.T)  # (N, N-1): self-similarity is a constant 1, dropped
    if labels is not None:
        wrong = teacher_errors(t, _offdiag(labels[:, None] == labels[None, :]))
        if kind == "mse":
            return ((s - t).pow(2) * ~wrong).sum() / (~wrong).sum().clamp_min(1)
        s, t = s.masked_fill(wrong, -1e4), t.masked_fill(wrong, -1e4)  # probability 0 on both sides
    if kind == "kl":
        return F.kl_div(F.log_softmax(s / temp, 1), F.softmax(t / temp, 1), reduction="batchmean")
    if kind == "mse":
        return F.mse_loss(s, t)
    raise ValueError(f"relation kind must be kl | mse, got {kind!r}")


def logit_kd_loss(logits: torch.Tensor, t_logits: torch.Tensor, temp: float = 4.0) -> torch.Tensor:
    logits, t_logits = logits.float(), t_logits.float()
    if logits.shape != t_logits.shape:
        raise ValueError(f"student logits {tuple(logits.shape)} and teacher logits {tuple(t_logits.shape)} differ")
    return F.kl_div(F.log_softmax(logits / temp, 1), F.softmax(t_logits.detach() / temp, 1), reduction="batchmean") * temp**2


def id_loss(logits: torch.Tensor, labels: torch.Tensor, eps: float = 0.1, smoothing: str = "fastreid") -> torch.Tensor:
    logits = logits.float()
    if smoothing == "torch":
        return F.cross_entropy(logits, labels, label_smoothing=eps)
    if smoothing != "fastreid":
        raise ValueError(f"smoothing must be fastreid | torch, got {smoothing!r}")
    if not 0 <= eps < 1:
        raise ValueError(f"label_smoothing must be in [0, 1), got {eps}")
    c = logits.shape[1]
    target = torch.full_like(logits, eps / (c - 1)).scatter_(1, labels[:, None], 1 - eps)
    return -(target * F.log_softmax(logits, 1)).sum(1).mean()


def triplet_loss(feat: torch.Tensor, labels: torch.Tensor, margin: float = 0.3, soft: bool = False, normalize: bool = True) -> torch.Tensor:
    feat = feat.float()
    if normalize:
        feat = F.normalize(feat)
    sq = feat.pow(2).sum(1)
    dist = (sq[:, None] + sq[None, :] - 2 * feat @ feat.T).clamp_min(1e-12).sqrt()
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=feat.device)
    pos, neg = same & ~eye, ~same
    valid = pos.any(1) & neg.any(1)
    if not valid.any():
        return feat.sum() * 0.0
    d_ap = dist.masked_fill(~pos, float("-inf")).max(1).values[valid]
    d_an = dist.masked_fill(~neg, float("inf")).min(1).values[valid]
    return (F.softplus(d_ap - d_an) if soft else F.relu(d_ap - d_an + margin)).mean()


def circle_loss(feat: torch.Tensor, labels: torch.Tensor, margin: float = 0.25, scale: float = 64.0) -> torch.Tensor:
    f = F.normalize(feat.float())
    s = _offdiag(f @ f.T)
    pos = _offdiag(labels[:, None] == labels[None, :])
    valid = pos.any(1) & (~pos).any(1)
    if not valid.any():
        return feat.float().sum() * 0.0
    a_p, a_n = (1 + margin - s.detach()).clamp_min(0), (s.detach() + margin).clamp_min(0)
    l_p = torch.logsumexp((-scale * a_p * (s - (1 - margin))).masked_fill(~pos, float("-inf")), 1)[valid]
    l_n = torch.logsumexp((scale * a_n * (s - margin)).masked_fill(pos, float("-inf")), 1)[valid]
    return F.softplus(l_p + l_n).mean() / scale  # / scale: the same order of magnitude as the triplet loss


class DistillLoss(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        unknown = set(cfg) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown loss keys {sorted(unknown)}; allowed: {sorted(DEFAULTS)}")
        self.cfg = {**DEFAULTS, **cfg}
        bad = set(self.cfg["weights"]) - set(TERMS)
        if bad:
            raise ValueError(f"unknown loss weights {sorted(bad)}; allowed: {list(TERMS)}")
        self.weights = {k: float(v) for k, v in self.cfg["weights"].items() if float(v) != 0}
        if any(v < 0 for v in self.weights.values()):
            raise ValueError("loss weights must be >= 0")
        if not self.weights:
            raise ValueError("all loss weights are 0")

    def forward(self, out: dict, labels: torch.Tensor, t_feat: torch.Tensor | None = None, t_logits: torch.Tensor | None = None,
                internal_from: int | None = None):
        c, w = self.cfg, self.weights
        ours = labels >= internal_from if internal_from is not None else torch.zeros_like(labels, dtype=torch.bool)
        veri = ~ours
        need_feat = [k for k in ("embed", "relation") if k in w]
        if need_feat and t_feat is None:
            raise ValueError(f"loss terms {need_feat} need the teacher feature (t_feat)")
        if "logit" in w and t_logits is None:
            raise ValueError("loss term 'logit' needs the teacher logits (t_logits)")
        terms = {}
        if "embed" in w:
            terms["embed"] = embed_loss(out["proj"], t_feat, c["embed_kind"])
        if "relation" in w:
            terms["relation"] = relation_loss(out["feat"], t_feat, c["relation_kind"], c["relation_temp"], labels if c["relation_fix"] else None)
        if "logit" in w:
            terms["logit"] = logit_kd_loss(out["logits"][veri], t_logits[veri], c["logit_temp"])
        if "id" in w:
            terms["id"] = id_loss(out["logits"][veri], labels[veri], c["label_smoothing"], c["smoothing"]) * veri.float().mean()
            if ours.any():
                terms["id"] = terms["id"] + id_loss(out["logits_int"][ours], labels[ours] - internal_from, c["label_smoothing"], c["smoothing"]) * ours.float().mean()
        if "triplet" in w:
            terms["triplet"] = triplet_loss(out["feat"], labels, c["triplet_margin"], c["triplet_soft"], c["triplet_norm"])
        if "circle" in w:
            terms["circle"] = circle_loss(out["feat"], labels, c["circle_margin"], c["circle_scale"])
        total = sum(w[k] * v for k, v in terms.items())
        parts = {k: float(v.detach()) for k, v in terms.items()}
        parts["total"] = float(total.detach())
        return total, parts
