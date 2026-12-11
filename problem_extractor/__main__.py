"""Entry point: python -m problem_extractor --config configs/problem_extractor.yaml [--dry_run]"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .inputs import load_config
from .pipeline import run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="problem_extractor")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--dry_run", action="store_true", help="write problems.json and summaries only, no crops")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    cfg = load_config(args.config, dry_run=args.dry_run)
    s = run(cfg, args.config)
    print(f"dry_run={s['dry_run']} videos={s['n_videos']} problems={s['n_problems']} by_type={s['by_type']} "
          f"out={Path(cfg['out_dir']).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
