"""Run: per video, read eval outputs and tracking, build problems, write problems.json; then (unless dry run) export crops."""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from .crops import export_video_crops, reset_video_dir
from .inputs import (EVAL_KINDS, eval_folder, find_eval_files, find_tracking_file, read_video_csv, tracking_folder,
                     tracking_index)
from .parsers import parse_tracking, read_text
from .problems import TYPE_ORDER, build_problems, number_problems

log = logging.getLogger("problem_extractor")
PROBLEM_CSV_FIELDS = ["video_id", "problem_id", "type", "frame", "hypo_ids", "gt_ids"]


def _git_root_of(path: Path) -> Optional[Path]:
    for p in [path, *path.parents]:
        if (p / ".git").exists():
            return p
    return None


def check_out_dir(out_dir: Path) -> None:
    repo = _git_root_of(out_dir.resolve())
    if repo is not None:
        raise SystemExit(f"refusing to write inside a git repository ({repo}); set out_dir elsewhere")


def run(cfg: dict, config_path: Path) -> dict:
    out = Path(cfg["out_dir"]).resolve()
    check_out_dir(out)
    csv_path = Path(cfg["csv"]).resolve()
    if not csv_path.is_file():
        raise SystemExit(f"csv not found: {csv_path}")
    entries = read_video_csv(csv_path)
    if cfg.get("video_ids") is not None:
        wanted = {str(v) for v in cfg["video_ids"]}
        known = {e.video_id for e in entries}
        for v in sorted(wanted - known):
            log.warning("video_ids lists %s, which is not in the csv", v)
        entries = [e for e in entries if e.video_id in wanted]
    if not entries:
        raise SystemExit("no videos selected")

    prob_root = out / "problems"
    set_root = out / "problem_set" / "videos"
    if not cfg["overwrite"] and not cfg["dry_run"]:
        # problems.json is regenerated deterministically on every run, so only the crop dataset is protected
        existing = [str(set_root / e.video_id / "meta.json") for e in entries
                    if (set_root / e.video_id / "meta.json").exists()]
        if existing:
            raise SystemExit(f"outputs exist and overwrite is false (first: {existing[0]}); set overwrite: true or a new out_dir")

    tdir = tracking_folder(cfg)
    index = tracking_index(tdir)
    edir = eval_folder(Path(cfg["eval_all"]).resolve())
    if not edir.is_dir():
        log.warning("eval folder %s does not exist; all eval files treated as missing", edir)

    all_rows: List[dict] = []
    videos: Dict[str, dict] = {}
    totals: Dict[str, int] = {t: 0 for t in TYPE_ORDER}
    for e in entries:
        vs: dict = {"errors": [], "warnings": [], "missing_eval_files": [], "tracking_file": None}
        videos[e.video_id] = vs
        try:
            tf = find_tracking_file(index, e.video_id)
        except ValueError as exc:
            log.error(str(exc))
            vs["errors"].append(str(exc))
            tf = None
        if tf is None:
            log.warning("%s: no tracking file under %s/*/; treated as empty", e.video_id, tdir)
            vs["missing_eval_files"].append("tracking")
        vs["tracking_file"] = str(tf) if tf else None
        tracking, bad_tr = parse_tracking(read_text(tf) or "", cfg["frame_base"]) if tf else ({}, 0)
        if bad_tr:
            vs["warnings"].append(f"tracking: {bad_tr} bad lines skipped")

        files = find_eval_files(edir, e.video_id)
        texts = {}
        for kind in EVAL_KINDS:
            if files[kind] is None:
                vs["missing_eval_files"].append(kind)
                log.warning("%s: missing eval file kind %s; treated as empty", e.video_id, kind)
            texts[kind] = read_text(files[kind])
        try:
            records, info = build_problems(e.video_id, texts["list_associations"], texts["significant_switchs"],
                                           texts["swaps"], texts["track"], tracking, cfg["frame_base"])
        except (ValueError, SyntaxError) as exc:
            log.error("%s: cannot parse eval outputs: %s", e.video_id, exc)
            vs["errors"].append(f"parse: {exc}")
            continue
        vs["bad_lines"] = info["bad_lines"]
        vs["warnings"].extend(info["warnings"])
        for w in info["warnings"]:
            log.warning("%s: %s", e.video_id, w)
        problems = number_problems(e.video_id, records)
        counts = {t: 0 for t in TYPE_ORDER}
        for p in problems:
            counts[p["type"]] += 1
            totals[p["type"]] += 1
            all_rows.append({"video_id": e.video_id, "problem_id": p["problem_id"], "type": p["type"],
                             "frame": "" if p["frame"] is None else p["frame"],
                             "hypo_ids": ";".join(map(str, p["hypo_ids"])), "gt_ids": ";".join(map(str, p["gt_ids"]))})
        vs["n_problems"] = len(problems)
        vs["counts"] = counts
        vs["eval_files"] = {k: (files[k].name if files[k] else None) for k in EVAL_KINDS}

        pdir = prob_root / e.video_id
        pdir.mkdir(parents=True, exist_ok=True)
        with open(pdir / "problems.json", "w", encoding="utf-8") as f:
            json.dump(problems, f, indent=2)
        log.info("%s: %d problems %s", e.video_id, len(problems), counts)

        if cfg["dry_run"]:
            continue
        if not e.video_file.is_file():
            msg = f"video file not found: {e.video_file}"
            log.error("%s: %s; no crops written", e.video_id, msg)
            vs["errors"].append(msg)
            continue
        video_out = set_root / e.video_id
        if cfg["overwrite"]:
            reset_video_dir(video_out)
        src = {"tracking_file": vs["tracking_file"], "video_file": str(e.video_file),
               "eval_files": vs["eval_files"]}
        try:
            meta = export_video_crops(e.video_id, e.video_file, video_out, problems, tracking,
                                      int(cfg["window_frames"]), int(cfg["crop_size"]), int(cfg["min_box_px"]), src)
        except RuntimeError as exc:
            log.error("%s: crop export failed: %s", e.video_id, exc)
            vs["errors"].append(f"crops: {exc}")
            continue
        vs["n_crops"] = meta["n_crops"]
        vs["n_rejected"] = len(meta["rejected_crops"])
        vs["label_source_counts"] = meta["label_source_counts"]
        log.info("%s: %d crops, %d rejected", e.video_id, meta["n_crops"], len(meta["rejected_crops"]))

    prob_root.mkdir(parents=True, exist_ok=True)
    with open(prob_root / "problem_summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PROBLEM_CSV_FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    summary = {
        "config": str(config_path), "dry_run": cfg["dry_run"], "n_videos": len(entries),
        "n_problems": sum(totals.values()), "by_type": totals, "videos": videos,
    }
    with open(prob_root / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
