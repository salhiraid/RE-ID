"""Distillation trainer: FastReID teacher (frozen, online) -> small student on VeRi-776.

Usage (repo root, PYTHONPATH = repo root):
    python -m distill.train --config configs/distill/osnet_x0_5.yaml [--set train.epochs=2 --set data.root=/data/VeRi]
                            [--resume [--force-resume]] [--device cuda]
    # server wrapper with the env defaults: scripts/train_distill.sh <config.yaml>

Config: YAML with `base:` inheritance (dicts merged, lists replaced); configs/distill/base.yaml holds every key and default.
Unknown keys, wrong types and bad values stop the run with a message. Env fallbacks: VERI_ROOT (data.root), REID_WEIGHTS and
REID_REPO (teacher.weights / teacher.repo), REID_DEVICE (device). Keys are documented in docs/DISTILLATION.md.

One augmented 256x256 view per image goes to the teacher (no grad) AND to the student, which resizes it to student_input
inside Student.encode. At start the teacher's ID top-1 on `teacher.sanity_images` train images must reach
`teacher.sanity_min_acc`, else the run aborts (wrong pid map / data root). LR is a pure function of the iteration (linear
warmup, then cosine), so --resume continues at the exact epoch and LR.

data.internal.root adds our own vehicles (internal_dataset): every batch = p x k VeRi images + internal.p x k internal images, chosen by
distill.internal.LookalikeSampler. The internal val split is then evaluated too and best.pth is chosen by eval.select (default int_tar1).

Artifacts in <output.dir>/<id>/: config.yaml (resolved), log.jsonl (one json per epoch), best.pth (best eval.select, VeRi mAP by
default, or the last epoch when eval is off), last.pth (a student checkpoint plus optimizer / scaler / best state, for --resume), metrics.json, tb/
(optional). A line is appended to output.log_md when the run finishes. `--resume` refuses a config whose data / student / loss / train
sections differ from the run's config.yaml (the keys are listed) unless `--force-resume`; the new config is then saved as
config.resume_<n>.yaml, config.yaml itself is written once. last.pth also holds the teacher reference result.
output.overwrite=true removes the old artifacts only after the label-count and teacher-sanity checks passed.

Library: run(cfg, teacher=None, device=None, resume=False, stop_after=None, config_path="-", force_resume=False) -> metrics dict. `teacher` can be injected (tests);
`stop_after=N` stops after N epochs without finishing (time-limited jobs, tests), the schedule keeps its full length;
`config_path` is only the text written to the LOG.md line.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import difflib
import json
import math
import os
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import ConcatDataset, DataLoader

from . import eval_veri
from .data import TEACHER_SIZE, VeRiDataset, build_transform, check_label_count
from .internal import InternalDataset, LookalikeSampler, MixedSampler, evaluate_internal, scores
from .losses import DistillLoss
from .models import DEFAULTS as STUDENT_DEFAULTS
from .models import build_student, check_embed_dim, count_params, save_student
from .sampler import PKBatchSampler
from .teacher import build_teacher, id_sanity

ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "configs" / "distill" / "base.yaml"

# ---- config -------------------------------------------------------------------------------------------------------

# type of keys whose default is null (types of the others come from base.yaml)
NULL_TYPES = {"id": str, "device": str, "data.root": str, "data.label_map": str, "data.internal.root": str, "eval.select": str,
              "student.pretrained_path": str, "teacher.weights": str, "teacher.repo": str,
              "train.batches_per_epoch": int, "student.embed_dim": int, "data.aug.color_jitter": dict, "output.log_md": str}
SELECT = ("mAP", "int_tar1", "int_tar1_hard", "int_top1", "int_top1_hard")
NUMBER = {"train.warmup_epochs", "student.cls_scale", "student.internal_scale"}  # default is an int but fractions are fine
OPEN = {"loss.weights", "data.aug"}  # free dicts, validated by DistillLoss / build_transform
ENUMS = {"student.source": ("auto", "torchreid", "timm", "torchvision"), "train.optimizer": ("sgd", "adamw"),
         "loss.embed_kind": ("cosine", "l2"), "loss.relation_kind": ("kl", "mse"), "loss.smoothing": ("fastreid", "torch"), "data.label_order": ("string", "numeric"),
         "eval.select": SELECT}
MINIMA = {"data.internal.p": 2, "data.internal.team": 1, "data.internal.occlude_prob": 0, "data.internal.synthetic_max": 0, "data.internal.synthetic_from": 0,
          "seed": 0, "data.num_workers": 0, "teacher.sanity_images": 0, "teacher.sanity_min_acc": 0, "train.p": 2, "train.k": 1,
          "train.epochs": 1, "train.batches_per_epoch": 1, "train.lr": 0, "train.momentum": 0, "train.weight_decay": 0,
          "train.warmup_epochs": 0, "train.warmup_start_factor": 0, "train.min_lr": 0, "train.grad_clip": 0, "student.cls_scale": 0, "student.internal_scale": 0,
          "eval.every": 0, "eval.batch": 1, "eval.workers": 0, "loss.relation_temp": 1e-6, "loss.logit_temp": 1e-6}


class _Loader(yaml.SafeLoader):
    """SafeLoader that also reads 1e-5 / 5E3 (no dot) as floats; plain PyYAML returns the string "1e-5"."""


_Loader.add_implicit_resolver("tag:yaml.org,2002:float", re.compile(r"^[-+]?[0-9][0-9_]*(?:\.[0-9_]*)?[eE][-+]?[0-9]+$"), list("-+0123456789"))


def _yaml(text: str):
    return yaml.load(text, Loader=_Loader)  # noqa: S506  (SafeLoader subclass)


def die(msg: str):
    raise SystemExit(f"config error: {msg}")


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _read(path: Path, seen: tuple = ()) -> dict:
    path = Path(path).resolve()
    if path in seen:
        die(f"base cycle: {' -> '.join(map(str, seen + (path,)))}")
    if not path.is_file():
        die(f"config file not found: {path}")
    cfg = _yaml(path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        die(f"{path}: the top level must be a mapping")
    base = cfg.pop("base", None)
    if base is None:
        return cfg
    if not isinstance(base, str):
        die(f"{path}: base must be a path string")
    return _merge(_read(path.parent / base, seen + (path,)), cfg)


def _set_path(cfg: dict, dotted: str, value: Any) -> None:
    *parents, last = dotted.split(".")
    for p in parents:
        cfg = cfg.setdefault(p, {})
        if not isinstance(cfg, dict):
            die(f"--set {dotted}: {p!r} is not a section")
    cfg[last] = value


def parse_sets(items) -> dict:
    """["a.b=3", "c=[1, 2]"] -> {"a.b": 3, "c": [1, 2]} (values parsed as YAML)."""
    out = {}
    for item in items or ():
        key, eq, raw = item.partition("=")
        if not eq or not key:
            die(f"--set expects key=value, got {item!r}")
        out[key.strip()] = _yaml(raw)
    return out


def _type_ok(value, want) -> bool:
    if want is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if want is int:
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, want)


def _walk(cfg: dict, ref: dict, path: str) -> None:
    for key, value in cfg.items():
        here = f"{path}.{key}" if path else key
        if key not in ref:
            close = difflib.get_close_matches(key, list(ref), n=1)
            die(f"unknown key {here!r}" + (f" (did you mean {(path + '.' if path else '') + close[0]!r}?)" if close else f"; allowed: {sorted(ref)}"))
        default = ref[key]
        if isinstance(default, dict) and here not in NULL_TYPES:
            if not isinstance(value, dict):
                die(f"{here} must be a mapping, got {value!r}")
            if here not in OPEN:
                _walk(value, default, here)
            continue
        if value is None:
            if default is not None and here not in NULL_TYPES:  # NULL_TYPES keys accept null (output.log_md: null = no LOG line)
                die(f"{here} must not be null")
            continue
        want = float if here in NUMBER else type(default) if default is not None else NULL_TYPES.get(here)
        if want is None:
            die(f"{here}: no type known (internal)")
        if not _type_ok(value, want):
            die(f"{here} must be {want.__name__}, got {value!r} ({type(value).__name__})")
        if here in ENUMS and value not in ENUMS[here]:
            die(f"{here} must be one of {list(ENUMS[here])}, got {value!r}")
        if here in MINIMA and value < MINIMA[here]:
            die(f"{here} must be >= {MINIMA[here]}, got {value!r}")


def validate(cfg: dict) -> dict:
    """Raise SystemExit with a clear message on unknown keys, wrong types or bad values. Returns cfg."""
    ref = _read(BASE_CONFIG)
    _walk(cfg, ref, "")
    for section in ref:
        if isinstance(ref[section], dict) and section not in cfg:
            die(f"missing section {section!r}")
    s = cfg["student"]["student_input"]
    if not (isinstance(s, list) and len(s) == 2 and all(_type_ok(v, int) and v >= 8 for v in s)):
        die(f"student.student_input must be [H, W] with integers >= 8, got {s!r}")
    try:
        check_embed_dim(cfg["student"]["embed_dim"], cfg["student"]["allow_large_embed"])
    except ValueError as exc:
        die(str(exc))
    ex = cfg["data"]["exclude_pids"]
    if not all(_type_ok(v, int) for v in ex):
        die(f"data.exclude_pids must be a list of integer pids, got {ex!r}")
    if cfg["id"] is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", cfg["id"]):
        die(f"id {cfg['id']!r} may only contain letters, digits, _ . -")
    dev = cfg["device"]
    if dev is not None and not re.fullmatch(r"cpu|cuda(:\d+)?", dev):
        die(f"device must be cpu, cuda or cuda:N, got {dev!r}")
    t = cfg["train"]
    if cfg["data"]["internal"]["root"] is None and (cfg["eval"]["select"] or "mAP") != "mAP":
        die(f"eval.select {cfg['eval']['select']!r} needs data.internal.root")
    if t["warmup_epochs"] >= t["epochs"]:
        die(f"train.warmup_epochs ({t['warmup_epochs']}) must be smaller than train.epochs ({t['epochs']})")
    if t["min_lr"] > t["lr"]:
        die("train.min_lr must not exceed train.lr")
    if "size" in cfg["data"]["aug"]:
        die("data.aug.size is fixed to the teacher size 256x256; set student.student_input for the student")
    try:
        loss = DistillLoss(cfg["loss"])
        build_transform({**cfg["data"]["aug"], "size": TEACHER_SIZE}, train=True)
    except (ValueError, TypeError) as exc:
        die(str(exc))
    for key in ("flip_prob", "erase_prob", "pad"):
        v = cfg["data"]["aug"].get(key)
        if v is not None and not _type_ok(v, float):
            die(f"data.aug.{key} must be a number, got {v!r}")
    if "triplet" in loss.weights and t["k"] < 2:
        die("the triplet loss needs train.k >= 2 (a positive per anchor)")
    return cfg


def resolve_env(cfg: dict) -> dict:
    """Fill the null data / teacher / device entries from the environment (VERI_ROOT, REID_WEIGHTS, REID_REPO, REID_DEVICE)."""
    for sect, key, env in (("data", "root", "VERI_ROOT"), ("teacher", "weights", "REID_WEIGHTS"), ("teacher", "repo", "REID_REPO")):
        if cfg[sect][key] is None and os.environ.get(env, "").strip():
            cfg[sect][key] = os.environ[env].strip()
    if cfg["device"] is None and os.environ.get("REID_DEVICE", "").strip():
        cfg["device"] = os.environ["REID_DEVICE"].strip().lower()
    return cfg


def load_config(path, overrides: dict | None = None) -> dict:
    """Read path (with its base chain), apply dotted-key overrides, fill id and env fallbacks, validate. -> resolved dict."""
    cfg = _read(Path(path))
    for key, value in (overrides or {}).items():
        _set_path(cfg, key, value)
    if cfg.get("id") is None:
        cfg["id"] = Path(path).stem
    cfg = _merge(_read(BASE_CONFIG), cfg)  # every config is completed with the defaults, base: or not
    return validate(resolve_env(cfg))


# ---- schedule / optimiser ------------------------------------------------------------------------------------------

def lr_at(it: int, total: int, warmup: int, base: float, min_lr: float, start_factor: float) -> float:
    """LR of iteration `it` (0-based): linear warmup from base * start_factor over `warmup` iterations, then cosine to min_lr."""
    if it < warmup:
        return base * (start_factor + (1 - start_factor) * it / warmup)
    progress = min(1.0, (it - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (base - min_lr) * (1 + math.cos(math.pi * progress))


def build_optimizer(student, t: dict):
    decay, no_decay = [], []
    for p in student.parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)  # biases and BN
    groups = [{"params": decay, "weight_decay": t["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}]
    if t["optimizer"] == "sgd":
        return torch.optim.SGD(groups, lr=t["lr"], momentum=t["momentum"], nesterov=t["nesterov"] and t["momentum"] > 0)
    return torch.optim.AdamW(groups, lr=t["lr"])


def _seed(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    elif torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True


def log(*a) -> None:
    print(*a, flush=True)


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _flat(res: dict) -> dict:
    return {"mAP": res["mAP"], **{f"rank{k}": v for k, v in res["CMC"].items()}}


def _evaluate(student, cfg: dict, device) -> dict:
    e = cfg["eval"]
    student.eval()
    try:
        out = _flat(eval_veri.run(student.encode, cfg["data"]["root"], e["batch"], str(device), e["flip_test"], e["workers"]))
        if cfg["data"]["internal"]["root"] is not None:
            out.update(evaluate_internal(student.encode, cfg["data"]["internal"]["root"], "val", e["batch"], str(device), e["workers"]))
        return out
    finally:
        student.train()


def _summary(cfg: dict, device, params: dict, n_train: int, bpe: int) -> None:
    t, s, d = cfg["train"], cfg["student"], cfg["data"]
    w = {k: v for k, v in cfg["loss"]["weights"].items() if v}
    log(f"[config] id={cfg['id']} device={device} seed={cfg['seed']} data={d['root']} ({n_train} train images)")
    log(f"[config] teacher={cfg['teacher']['weights'] or '(injected)'} student={s['backbone']} pretrained={s['pretrained_path'] or s['pretrained']} "
        f"input={s['student_input']} embed_dim={s['embed_dim'] or 'backbone width'} cls_scale={s['cls_scale']}")
    log(f"[config] params total={params['total']:,} deploy={params['deploy']:,}")
    log(f"[config] loss weights={w} batch={t['p']}x{t['k']} epochs={t['epochs']} batches/epoch={bpe} {t['optimizer']} lr={t['lr']} "
        f"warmup={t['warmup_epochs']} amp={t['amp']} eval every {cfg['eval']['every']}")


def _append_log_md(path: Path, cfg: dict, metrics: dict, student_cfg: dict, config_path: str) -> None:
    best = metrics["best"]
    res = f"mAP {best['mAP'] * 100:.1f} R1 {best['rank1'] * 100:.1f}" if best else "no eval"
    h, w = metrics["input_size"]
    p = metrics["params"]
    if best and best.get("int_tar1") is not None:
        res += f", internal TAR@FAR1% {best['int_tar1'] * 100:.1f}" + (f" top-1 {best['int_top1'] * 100:.1f}" if best["int_top1"] is not None else "")
    note = f"{student_cfg['backbone']}, embed {metrics['embed_dim']}, input {h}x{w}, {p['deploy'] / 1e6:.2f}M deploy / {p['total'] / 1e6:.2f}M total params, {metrics['epochs_done']} epochs"
    if metrics["teacher_reference"]:
        note += f", teacher mAP {metrics['teacher_reference']['mAP'] * 100:.1f}"
    row = f"| {dt.date.today().isoformat()} | {cfg['id']} | {config_path} | {res} | {note} |\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    head = "# Experiment log\n\n| Date | ID | Config | Key metrics | Notes |\n|---|---|---|---|---|\n"
    text = path.read_text(encoding="utf-8") if path.exists() else head
    path.write_text(text + ("" if text.endswith("\n") else "\n") + row, encoding="utf-8")


def config_diff(old: dict, new: dict, sections=("data", "student", "loss", "train"), ignore=("data.num_workers",)) -> list[str]:
    """["train.lr: 0.05 -> 0.1", ...]: the keys of the given sections whose value differs between two resolved configs."""
    def flat(d, prefix):
        for k, v in d.items():
            if isinstance(v, dict) and v:
                yield from flat(v, f"{prefix}{k}.")
            else:
                yield f"{prefix}{k}", v

    a = dict(flat({s: old.get(s, {}) for s in sections}, ""))
    b = dict(flat({s: new.get(s, {}) for s in sections}, ""))
    return [f"{k}: {a.get(k, '(absent)')!r} -> {b.get(k, '(absent)')!r}" for k in sorted(set(a) | set(b)) if k not in ignore and a.get(k) != b.get(k)]


# ---- the run -------------------------------------------------------------------------------------------------------

ARTIFACTS = ("config.yaml", "log.jsonl", "best.pth", "last.pth", "metrics.json", *(f"config.resume_{i}.yaml" for i in range(1, 100)))


def run(cfg: dict, teacher=None, device=None, resume: bool = False, stop_after: int | None = None, config_path: str = "-",
        force_resume: bool = False) -> dict:
    cfg = validate(copy.deepcopy(cfg))
    if not cfg["id"]:
        die("id is not set")
    t, d, tc = cfg["train"], cfg["data"], cfg["teacher"]
    root = d["root"]
    if not root or not Path(root).is_dir():
        die("data.root (or env VERI_ROOT) must be the VeRi-776 folder; got " + repr(root))
    device = torch.device(device or cfg["device"] or "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        die("device is cuda but torch.cuda.is_available() is False; use --device cpu or fix the CUDA install")
    out = Path(cfg["output"]["dir"]) / cfg["id"]
    wipe, diff = False, []
    if resume:
        if not (out / "last.pth").is_file():
            die(f"--resume: {out / 'last.pth'} does not exist")
        if (out / "config.yaml").is_file():
            old = _merge(_yaml(BASE_CONFIG.read_text(encoding="utf-8")), _yaml((out / "config.yaml").read_text(encoding="utf-8")))
            diff = config_diff(old, cfg)  # keys newer than the run count as their default, which is what the run did
            if diff and not force_resume:
                die(f"--resume: the config differs from {out / 'config.yaml'} (the run it continues):\n  " + "\n  ".join(diff)
                    + "\nrestore those values, or pass --force-resume to continue anyway (the new config is saved as config.resume_<n>.yaml)")
    elif out.is_dir() and any(out.iterdir()):
        if not cfg["output"]["overwrite"]:
            die(f"{out} already exists and is not empty; use --resume, set output.overwrite=true, or another id")
        wipe = True  # the old artifacts are removed below, once the label guards have passed

    _seed(cfg["seed"], cfg["deterministic"])
    if teacher is None:
        if not (tc["weights"] and tc["repo"]):
            die("teacher.weights and teacher.repo (or env REID_WEIGHTS / REID_REPO) are required")
        teacher = build_teacher(tc["weights"], tc["repo"], str(device))
    teacher.to(device).eval()

    lm_path = d["label_map"]
    if lm_path is not None and not Path(lm_path).is_file():
        die(f"data.label_map {lm_path!r} does not exist (write it with python -m distill.check_labels --data-root <VeRi> --n 6000 --write-map {lm_path})")
    try:
        train_ds = VeRiDataset(root, "train", build_transform({**d["aug"], "size": TEACHER_SIZE}, train=True), exclude_pids=d["exclude_pids"],
                               label_order=d["label_order"], label_map=lm_path)
    except ValueError as exc:  # e.g. a train pid that is neither mapped nor excluded in the label map
        die(str(exc))
    if train_ds.label_map is not None:
        lm = train_ds.label_map
        log(f"[labels] label map {lm_path} (sha256 {lm['sha256'][:12]}): labels = teacher rows, {len(lm['excluded_pids'])} excluded pids {lm['excluded_pids']}, "
            f"{train_ds.dropped_images} train images dropped; data.label_order / exclude_pids ignored")
    try:
        check_label_count(train_ds, teacher.num_classes)  # first: a different count shifts every label after the gap
    except ValueError as exc:
        die(str(exc))
    if tc["sanity_min_acc"] > 0 and tc["sanity_images"] > 0:
        plain = VeRiDataset(root, "train", build_transform({"size": TEACHER_SIZE}, train=False), exclude_pids=d["exclude_pids"],
                            label_order=d["label_order"], label_map=lm_path)
        acc = id_sanity(teacher, plain, tc["sanity_images"], 32, str(device))
        log(f"[teacher] ID top-1 on {min(tc['sanity_images'], len(plain))} train images: {acc:.3f} (min {tc['sanity_min_acc']})")
        if acc < tc["sanity_min_acc"]:
            raise SystemExit(f"teacher sanity check failed: top-1 {acc:.3f} < {tc['sanity_min_acc']}. The train label map does not match the teacher's "
                             "classifier (wrong data root, pid relabel, or checkpoint). Run python -m distill.check_labels --write-map and set data.label_map. "
                             "Set teacher.sanity_min_acc=0 only to skip on purpose.")

    ic, ours = d["internal"], None
    select = cfg["eval"]["select"] or ("int_tar1" if ic["root"] else "mAP")
    if ic["root"] is not None:
        try:
            ours = InternalDataset(ic["root"], "train", build_transform({**d["aug"], "size": TEACHER_SIZE}, train=True), train_ds.num_classes, ic["occlude_prob"])
            LookalikeSampler(ours, ic["p"], t["k"])
            if cfg["eval"]["every"] > 0:  # with random features: is there enough to measure? (now, not after the first epochs)
                rows = InternalDataset(ic["root"], "val").rows
                probe = scores(np.random.default_rng(0).normal(size=(len(rows), 8)), rows)
                if select != "mAP" and probe[select] is None:
                    raise ValueError(f"the val split has too few pairs for eval.select {select} (same / different / look-alike pairs inside one "
                                     f"video: {probe['int_pairs']}); add val videos or choose another of {list(SELECT)}")
        except (ValueError, OSError) as exc:
            die(f"data.internal: {exc}")
        log(f"[internal] {ic['root']}: {len(ours)} train images of {ours.num_classes} vehicles in {len(ours.videos)} videos; best.pth by {select}")

    if wipe:
        for name in ARTIFACTS:
            (out / name).unlink(missing_ok=True)
        shutil.rmtree(out / "tb", ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)

    try:
        student = build_student({**cfg["student"], "num_classes": train_ds.num_classes, "teacher_dim": teacher.feat_dim,
                                 "num_internal": ours.num_classes if ours else 0}).to(device).train()
    except (ValueError, FileNotFoundError, RuntimeError) as exc:  # e.g. no internet for the ImageNet weights: the message says what to set
        die(str(exc))
    params = count_params(student)
    sampler = PKBatchSampler(train_ds.labels, t["p"], t["k"], cfg["seed"], t["batches_per_epoch"])
    data = train_ds
    if ours is not None:
        sampler = MixedSampler(sampler, LookalikeSampler(ours, ic["p"], t["k"], ic["team"], cfg["seed"], ic["synthetic_max"], ic["synthetic_from"]), len(train_ds))
        data = ConcatDataset([train_ds, ours])
    bpe = len(sampler)
    gen = torch.Generator()
    loader = DataLoader(data, batch_sampler=sampler, num_workers=d["num_workers"], pin_memory=device.type == "cuda", generator=gen)
    criterion = DistillLoss(cfg["loss"])
    optimizer = build_optimizer(student, t)
    use_amp = device.type == "cuda" and t["amp"]
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    total_it, warm_it = t["epochs"] * bpe, round(t["warmup_epochs"] * bpe)
    _summary(cfg, device, params, len(train_ds), bpe)

    start_epoch, best, ev_on, t_ref = 0, None, cfg["eval"]["every"] > 0, None
    if resume:
        ck = torch.load(out / "last.pth", map_location=device, weights_only=True)
        if {**STUDENT_DEFAULTS, **ck["student_config"]} != student.student_config:  # keys newer than the checkpoint = their default
            die(f"--resume: the student in {out / 'last.pth'} differs from the config ({ck['student_config']} vs {student.student_config})")
        student.load_state_dict(ck["state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, t_ref = int(ck["epoch"]), ck["best"], ck.get("teacher_reference")
        log(f"[resume] {out / 'last.pth'}: {start_epoch} epochs done, next epoch {start_epoch + 1}, lr "
            f"{lr_at(start_epoch * bpe, total_it, warm_it, t['lr'], t['min_lr'], t['warmup_start_factor']):.6f}")
    if not resume:
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    elif diff:  # forced: keep the original config.yaml, record the new one next to it
        n = 1 + len(list(out.glob("config.resume_*.yaml")))
        (out / f"config.resume_{n}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        log(f"[resume] --force-resume with a changed config ({len(diff)} keys); saved as config.resume_{n}.yaml")

    if cfg["eval"]["teacher_reference"] and not resume:
        t_ref = _flat(eval_veri.run(lambda x: teacher(x)[0], root, cfg["eval"]["batch"], str(device), cfg["eval"]["flip_test"], cfg["eval"]["workers"]))
        log(f"[teacher] VeRi reference mAP={t_ref['mAP'] * 100:.2f} R1={t_ref['rank1'] * 100:.2f}")
    elif resume and t_ref is None and (out / "metrics.json").is_file():  # last.pth written before it held the reference
        t_ref = json.loads((out / "metrics.json").read_text()).get("teacher_reference")
    writer = None
    if cfg["output"]["tensorboard"]:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(out / "tb"))

    t_start, epochs_run = time.time(), 0
    for epoch in range(start_epoch, t["epochs"]):
        if stop_after is not None and epochs_run >= stop_after:
            break
        t0 = time.time()
        sampler.set_epoch(epoch)
        torch.manual_seed(cfg["seed"] * 100003 + epoch)  # augmentation (main process) and the loader's worker seeds, per epoch
        gen.manual_seed(cfg["seed"] * 100003 + epoch)
        sums, lr = {}, 0.0
        for i, (img, labels, _, _) in enumerate(loader):
            lr = lr_at(epoch * bpe + i, total_it, warm_it, t["lr"], t["min_lr"], t["warmup_start_factor"])
            for g in optimizer.param_groups:
                g["lr"] = lr
            img, labels = img.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=use_amp and t["teacher_amp"]):
                t_feat, t_logits = teacher(img)
            with torch.autocast(device.type, enabled=use_amp):
                out_s = student(img)
            loss, parts = criterion({k: v.float() for k, v in out_s.items()}, labels, t_feat.float(), t_logits.float(),
                                    train_ds.num_classes if ours is not None else None)
            if not math.isfinite(parts["total"]):
                raise RuntimeError(f"non-finite loss at epoch {epoch + 1} batch {i}: {parts}; lower train.lr or check the data")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if t["grad_clip"] > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), t["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
        mean = {k: v / bpe for k, v in sums.items()}
        train_s = time.time() - t0
        done = epoch + 1
        ev = None
        if ev_on and (done % cfg["eval"]["every"] == 0 or done == t["epochs"]):
            ev = _evaluate(student, cfg, device)
            if best is None or ev[select] > best[select]:
                best = {**ev, "epoch": done}
                save_student(out / "best.pth", student, done, ev)
        if not ev_on:
            best = None
            save_student(out / "best.pth", student, done, {})  # no eval: best = the latest epoch
        _atomic_save({"student_config": student.student_config, "state_dict": student.state_dict(), "epoch": done, "metrics": ev or {},
                      "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "best": best, "teacher_reference": t_ref}, out / "last.pth")
        entry = {"epoch": done, "lr": lr, "loss": mean, "train_seconds": round(train_s, 2), "eval": ev, "seconds": round(time.time() - t0, 2)}
        with open(out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        if writer:
            for k, v in mean.items():
                writer.add_scalar(f"loss/{k}", v, done)
            writer.add_scalar("lr", lr, done)
            for k, v in (ev or {}).items():
                if isinstance(v, (int, float)):
                    writer.add_scalar(f"eval/{k}", v, done)
        log(f"[epoch {done}/{t['epochs']}] lr={lr:.5f} loss={mean['total']:.4f} " + " ".join(f"{k}={v:.4f}" for k, v in mean.items() if k != "total")
            + (f" | mAP={ev['mAP'] * 100:.2f} R1={ev['rank1'] * 100:.2f}" if ev else "")
            + "".join(f" {k}={v * 100:.2f}" for k, v in (ev or {}).items() if k.startswith("int_") and isinstance(v, float)) + f" | {train_s:.1f}s")
        epochs_run += 1
    if writer:
        writer.close()

    done = start_epoch + epochs_run
    metrics = {"id": cfg["id"], "student": student.student_config, "input_size": student.student_config["student_input"],
               "teacher_input": list(TEACHER_SIZE), "feat_dim": student.feat_dim, "embed_dim": student.feat_dim, "teacher_dim": teacher.feat_dim, "params": params, "epochs_done": done,
               "epochs": t["epochs"], "finished": done >= t["epochs"], "best": best, "teacher_reference": t_ref,
               "label_map": None if train_ds.label_map is None else {"path": str(lm_path), "sha256": train_ds.label_map["sha256"], "n_rows": train_ds.label_map["n_rows"],
                                                                      "excluded_pids": train_ds.label_map["excluded_pids"], "dropped_images": train_ds.dropped_images},
               "internal": None if ours is None else {"root": str(ic["root"]), "vehicles": ours.num_classes, "images": len(ours), "select": select},
               "seconds": round(time.time() - t_start, 1)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if metrics["finished"] and epochs_run > 0 and cfg["output"]["log_md"]:
        _append_log_md(Path(cfg["output"]["log_md"]), cfg, metrics, student.student_config, config_path)
    log(f"[done] {done}/{t['epochs']} epochs, best={best}; artifacts in {out}")
    return metrics


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(prog="python -m distill.train", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="configs/distill/<id>.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config key, e.g. --set train.epochs=2 (repeatable)")
    ap.add_argument("--resume", action="store_true", help="continue from <output.dir>/<id>/last.pth")
    ap.add_argument("--force-resume", action="store_true", help="with --resume: continue even if data / student / loss / train differ from the saved config.yaml")
    ap.add_argument("--device", help="cpu | cuda | cuda:N (default: config, then REID_DEVICE, then cpu)")
    args = ap.parse_args(argv)
    overrides = parse_sets(args.set)
    if args.device:
        overrides["device"] = args.device
    cfg = load_config(args.config, overrides)
    if args.force_resume and not args.resume:
        ap.error("--force-resume needs --resume")
    return run(cfg, resume=args.resume, config_path=str(args.config), force_resume=args.force_resume)


if __name__ == "__main__":
    main()
