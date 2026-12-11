"""Run: per video ID, read eval outputs and tracking, build problems, write problems.json; then (unless dry run) export crops.

Video IDs are the tracking prediction file stems. Eval files are looked up per ID; an ID with predictions and no eval
files still gets a problems.json (zero problems). An ID with eval files but no predictions is skipped and logged.
"""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from .crops import export_video_crops, reset_video_dir
from .inputs import (EVAL_KINDS, eval_folder, eval_ids, find_eval_files, find_tracking_file, find_video, read_csv_ids,
                     tracking_folder, tracking_index, video_index)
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
    csv_ids = None
    if cfg.get("csv"):
        csv_path = Path(cfg["csv"]).resolve()
        if not csv_path.is_file():
            raise SystemExit(f"csv not found: {csv_path}")
        csv_ids = set(read_csv_ids(csv_path))

    tdir = tracking_folder(cfg)
    index = tracking_index(tdir)
    edir = eval_folder(Path(cfg["eval_all"]).resolve())
    if not edir.is_dir():
        log.warning("eval folder %s does not exist; all eval files treated as missing", edir)

    # Selection: video_ids (explicit list) wins over the csv; with neither, every predicted id is selected.
    if cfg.get("video_ids") is not None:
        wanted: Optional[set] = {str(v) for v in cfg["video_ids"]}
        for v in sorted(wanted - set(index)):
            log.warning("video_ids lists %s, which has no tracking file under %s", v, tdir)
    else:
        wanted = csv_ids

    def selected(vid: str) -> bool:
        return wanted is None or vid in wanted

    ids_with_predictions = sorted(v for v in index if selected(v))
    ids_with_eval = sorted(v for v in eval_ids(edir) if selected(v))
    ids_skipped = sorted(set(ids_with_eval) - set(ids_with_predictions))
    for vid in ids_skipped:
        log.warning("%s: has eval files but no tracking prediction; skipped", vid)
    ids_processed = ids_with_predictions
    ids_without_eval = sorted(set(ids_processed) - set(ids_with_eval))
    if not ids_processed:
        raise SystemExit(f"no videos selected: {len(index)} tracking prediction(s) under {tdir}, "
                         f"none selected by csv/video_ids")

    prob_root = out / "problems"
    set_root = out / "problem_set" / "videos"
    if not cfg["overwrite"] and not cfg["dry_run"]:
        # problems.json is regenerated deterministically on every run, so only the crop dataset is protected
        existing = [str(set_root / vid / "meta.json") for vid in ids_processed
                    if (set_root / vid / "meta.json").exists()]
        if existing:
            raise SystemExit(f"outputs exist and overwrite is false (first: {existing[0]}); set overwrite: true or a new out_dir")

    videos_dir = cfg.get("videos_dir")
    vroot: Optional[Path] = None
    vindex = None
    if not cfg["dry_run"]:
        if videos_dir:
            vroot = Path(videos_dir).resolve()
            if not vroot.is_dir():
                log.warning("videos_dir %s does not exist; every video is reported in videos_missing", vroot)
            vindex = video_index(vroot)
        else:
            log.warning("videos_dir is not set: problems.json is written, no crops are written")

    all_rows: List[dict] = []
    videos: Dict[str, dict] = {}
    videos_missing: List[str] = []
    totals: Dict[str, int] = {t: 0 for t in TYPE_ORDER}
    for vid in ids_processed:
        vs: dict = {"errors": [], "warnings": [], "missing_eval_files": [], "tracking_file": None}
        videos[vid] = vs
        try:
            tf = find_tracking_file(index, vid)
        except ValueError as exc:
            log.error(str(exc))
            vs["errors"].append(str(exc))
            tf = None
        if tf is None:
            log.warning("%s: no tracking file under %s/*/; treated as empty", vid, tdir)
            vs["missing_eval_files"].append("tracking")
        vs["tracking_file"] = str(tf) if tf else None
        tracking, bad_tr = parse_tracking(read_text(tf) or "", cfg["frame_base"]) if tf else ({}, 0)
        if bad_tr:
            vs["warnings"].append(f"tracking: {bad_tr} bad lines skipped")

        files = find_eval_files(edir, vid)
        if vid in ids_without_eval:
            log.warning("%s: no eval files in %s; problems.json written with zero problems", vid, edir)
        texts = {}
        for kind in EVAL_KINDS:
            if files[kind] is None:
                vs["missing_eval_files"].append(kind)
                log.warning("%s: missing eval file kind %s; treated as empty", vid, kind)
            texts[kind] = read_text(files[kind])
        try:
            records, info = build_problems(vid, texts["list_associations"], texts["significant_switchs"],
                                           texts["swaps"], texts["track"], tracking, cfg["frame_base"])
        except (ValueError, SyntaxError) as exc:
            log.error("%s: cannot parse eval outputs: %s", vid, exc)
            vs["errors"].append(f"parse: {exc}")
            continue
        vs["bad_lines"] = info["bad_lines"]
        vs["warnings"].extend(info["warnings"])
        for w in info["warnings"]:
            log.warning("%s: %s", vid, w)
        problems = number_problems(vid, records)
        counts = {t: 0 for t in TYPE_ORDER}
        for p in problems:
            counts[p["type"]] += 1
            totals[p["type"]] += 1
            all_rows.append({"video_id": vid, "problem_id": p["problem_id"], "type": p["type"],
                             "frame": "" if p["frame"] is None else p["frame"],
                             "hypo_ids": ";".join(map(str, p["hypo_ids"])), "gt_ids": ";".join(map(str, p["gt_ids"]))})
        vs["n_problems"] = len(problems)
        vs["counts"] = counts
        vs["eval_files"] = {k: (files[k].name if files[k] else None) for k in EVAL_KINDS}

        pdir = prob_root / vid
        pdir.mkdir(parents=True, exist_ok=True)
        with open(pdir / "problems.json", "w", encoding="utf-8") as f:
            json.dump(problems, f, indent=2)
        log.info("%s: %d problems %s", vid, len(problems), counts)

        if cfg["dry_run"]:
            continue
        if vindex is None:
            vs["crops_skipped"] = "videos_dir not set"
            continue
        try:
            vfile = find_video(vindex, vid)
        except ValueError as exc:
            log.error("%s: %s", vid, exc)
            vs["errors"].append(str(exc))
            vfile = None
        if vfile is None:
            vs["crops_skipped"] = "video not found"
            videos_missing.append(vid)
            log.error("%s: no video %s.{mp4,avi,mov} under %s; no crops written", vid, vid, vroot)
            continue
        video_out = set_root / vid
        if cfg["overwrite"]:
            reset_video_dir(video_out)
        src = {"tracking_file": vs["tracking_file"], "video_file": str(vfile),
               "eval_files": vs["eval_files"]}
        try:
            meta = export_video_crops(vid, vfile, video_out, problems, tracking,
                                      int(cfg["window_frames"]), int(cfg["crop_size"]), int(cfg["min_box_px"]), src)
        except RuntimeError as exc:
            log.error("%s: crop export failed: %s", vid, exc)
            vs["errors"].append(f"crops: {exc}")
            continue
        vs["n_crops"] = meta["n_crops"]
        vs["n_rejected"] = len(meta["rejected_crops"])
        vs["label_source_counts"] = meta["label_source_counts"]
        log.info("%s: %d crops, %d rejected", vid, meta["n_crops"], len(meta["rejected_crops"]))

    prob_root.mkdir(parents=True, exist_ok=True)
    with open(prob_root / "problem_summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PROBLEM_CSV_FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    summary = {
        "config": str(config_path), "dry_run": cfg["dry_run"], "csv": cfg.get("csv"), "videos_dir": videos_dir,
        "n_videos": len(ids_processed), "n_problems": sum(totals.values()), "by_type": totals,
        "ids_with_predictions": ids_with_predictions, "ids_with_eval": ids_with_eval,
        "ids_processed": ids_processed, "ids_skipped_no_predictions": ids_skipped,
        "ids_without_eval": ids_without_eval, "videos_missing": videos_missing, "videos": videos,
    }
    with open(prob_root / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
