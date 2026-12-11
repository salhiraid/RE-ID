"""Entry point: python -m dataset_generator --config configs/dataset_generator.yaml [--mode dry_run|full]"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

from .pipeline import run

REQUIRED = ["dataset_root", "out_dir", "seed", "crop", "geometry", "class_map", "keep_classes",
            "ignore_labels", "viewpoint", "fps", "mode"]


def load_config(path: Path, overrides: dict) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for k in REQUIRED:
        if k not in cfg:
            raise SystemExit(f"{path}: missing key {k!r}")
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if cfg["mode"] not in ("dry_run", "full"):
        raise SystemExit(f"mode must be dry_run or full, got {cfg['mode']!r}")
    if cfg["geometry"]["ground_convention"] not in ("snippet", "alternative"):
        raise SystemExit("geometry.ground_convention must be snippet or alternative")
    if cfg["geometry"]["cut_by_edge_action"] not in ("reject", "keep_unreliable"):
        raise SystemExit("geometry.cut_by_edge_action must be reject or keep_unreliable")
    return cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dataset_generator")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--mode", choices=["dry_run", "full"], default=None, help="overrides config mode")
    ap.add_argument("--out-dir", type=Path, default=None, help="overrides config out_dir")
    ap.add_argument("--dataset-root", type=Path, default=None, help="overrides config dataset_root")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, {
        "mode": args.mode,
        "out_dir": str(args.out_dir) if args.out_dir else None,
        "dataset_root": str(args.dataset_root) if args.dataset_root else None,
    })
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    summary = run(cfg, args.config)
    print(f"mode={cfg['mode']} usable={summary['videos']['usable']} processed={summary['videos']['processed']} "
          f"failed={summary['videos']['failed']} kept={summary['kept']} removed={summary['removed_total']} "
          f"out={cfg['out_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
