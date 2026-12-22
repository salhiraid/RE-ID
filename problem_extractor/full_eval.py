"""One command, resumable: problems -> tracks -> split -> templates -> eval -> events -> temporal -> recovery (docs/FULL_EVAL.md section 2).

  python -m problem_extractor.full_eval --config <yaml> --encoder <module:function> --model-name <name> --work <dir> \
      [--device cuda|cpu] [--batch 64] [--preproc letterbox|unpad_stretch] [--val-frac 0.2] [--gate-radius-px 100] [--gate-road-m 3] \
      [--gate-road-speed-mps 40] [--max-lag 60] [--t-step 1] [--d-bins 1 2 5 10 20] \
      [--temporal-problems-only [--temporal-queries involved|all] [--temporal-no-sheets] [--temporal-sheet-queries 6] [--temporal-max-sheets N]] \
      [--recovery-post-frames 10] [--recovery-history-window 60] [--recovery-parts 3] [--recovery-per-part 2] \
      [--recovery-queries involved|all] [--recovery-no-sheets] [--recovery-max-sheets N] \
      [--steps ...]

A step whose output exists is skipped and says so; nothing is deleted or overwritten (the track set is built with
overwrite false whatever the config says; an unfinished track set, one without summary.json, is resumed). Several models
can share one --work: the split is made once, templates and kit results are per model, the comparison is rebuilt over
all evaluated models. Work dir and out_dir must be outside any git repository.
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import yaml

from . import event_eval, recovery_eval, temporal_eval
from .inputs import load_config
from .pipeline import check_out_dir
from .pipeline import run as run_problems
from .reid_problem import KIT
from .track_dataset import run as run_tracks
from reid_data import load_dataset_with_info  # noqa: E402  (the kit is on sys.path after the reid_problem import)
from reid_eval.common import read_json  # noqa: E402
from reid_eval.export import export_templates, load_callable  # noqa: E402
from reid_eval.model_compare import build_model_comparison  # noqa: E402
from reid_eval.split import DEFAULT_CRITERIA, eligible_videos  # noqa: E402
from reid_eval.universal import run_all  # noqa: E402
import make_split  # noqa: E402  (reid_eval_kit/make_split.py)

STEPS = ("problems", "tracks", "split", "templates", "eval", "events", "temporal", "recovery")
SPLIT_VERSION = "v1"


@dataclass
class Ctx:
    cfg: dict
    config_path: Path
    encoder: str
    model_name: str
    preproc: str
    batch: int
    device: str
    val_frac: float
    out: Path
    work: Path
    gate_radius_px: float = 100.0
    gate_road_m: float = 3.0
    gate_road_speed_mps: float = 40.0
    max_lag: int = 60
    t_step: int = 1
    d_bins: tuple = (1.0, 2.0, 5.0, 10.0, 20.0)
    temporal_problems_only: bool = False
    temporal_queries: str = "involved"
    temporal_sheets: bool = True
    temporal_sheet_queries: int = 6
    temporal_max_sheets: Optional[int] = None
    recovery_post_frames: int = 10
    recovery_history_window: int = 60
    recovery_parts: int = 3
    recovery_per_part: int = 2
    recovery_queries: str = "involved"
    recovery_sheets: bool = True
    recovery_max_sheets: Optional[int] = None

    @property
    def problems_dir(self) -> Path:
        return Path(self.cfg["problems_dir"]).resolve() if self.cfg.get("problems_dir") else self.out / "problems"

    @property
    def track_set(self) -> Path:
        return self.out / "track_set"

    @property
    def split_path(self) -> Path:
        return self.work / "split" / f"eval_split_{SPLIT_VERSION}.json"

    @property
    def label(self) -> str:
        return f"{self.model_name}__{self.preproc}"

    @property
    def templates(self) -> Path:
        return self.work / "templates"

    @property
    def results(self) -> Path:
        return self.work / "results"

    @property
    def events(self) -> Path:
        return self.work / "events" / self.label

    @property
    def temporal(self) -> Path:
        return self.work / ("temporal_problems" if self.temporal_problems_only else "temporal") / self.label

    @property
    def recovery(self) -> Path:
        return self.work / "recovery" / self.label


def need(path: Path, step: str) -> None:
    if not path.exists():
        raise SystemExit(f"{path} is missing: run the '{step}' step first")


def step_problems(c: Ctx) -> Tuple[bool, str]:
    if c.cfg.get("problems_dir"):  # given by the user: used as it is, never written
        found = sorted(c.problems_dir.glob("*/problems.json"))
        if not found:
            raise SystemExit(f"problems_dir {c.problems_dir} has no <id>/problems.json: fix it or unset problems_dir "
                             f"(full_eval then writes {c.out / 'problems'})")
        return True, f"problems_dir {c.problems_dir} has {len(found)} problems.json"
    marker = c.problems_dir / "summary.json"
    if marker.exists():
        return True, f"{marker} exists"
    s = run_problems({**c.cfg, "dry_run": True}, c.config_path)
    return False, f"{s['n_videos']} videos, {s['n_problems']} problems {s['by_type']} -> {c.out / 'problems'}"


def step_tracks(c: Ctx) -> Tuple[bool, str]:
    marker = c.track_set / "summary.json"
    if marker.exists():
        return True, f"{marker} exists"
    s = run_tracks({**c.cfg, "overwrite": False, "resume": True})
    return False, f"{len(s['videos'])} videos, {s['n_tracks']} tracks, {s['n_crops']} crops, {len(s['errors'])} errors -> {c.track_set}"


def step_split(c: Ctx) -> Tuple[bool, str]:
    if c.split_path.exists():
        return True, f"{c.split_path} exists"
    need(c.track_set / "summary.json", "tracks")
    records, infos = load_dataset_with_info(c.track_set, verbose=False, check_files=False, sample_images=0)
    eligible, why = eligible_videos(records, infos, DEFAULT_CRITERIA)
    if len(eligible) < 2:
        reasons = "\n".join(f"  {v}: {r}" for v, r in sorted(why.items())) or "  (no video in the track set)"
        raise SystemExit(f"split: {len(eligible)} eligible video(s) of {len(infos)}, at least 2 are needed (one validation, one test). "
                         f"Not eligible:\n{reasons}")
    n_val = min(max(1, round(c.val_frac * len(eligible))), len(eligible) - 1)  # python round; test keeps at least one video
    c.split_path.parent.mkdir(parents=True, exist_ok=True)
    rc = make_split.main(["--data", str(c.track_set), "--out", str(c.split_path), "--n-val", str(n_val),
                          "--n-test", str(len(eligible) - n_val)])
    if rc != 0:
        raise SystemExit("split: make_split refused the split (see the messages above)")
    return False, f"{len(eligible)} eligible videos: {n_val} validation, {len(eligible) - n_val} test -> {c.split_path}"


def step_templates(c: Ctx) -> Tuple[bool, str]:
    tdir = c.templates / c.label
    if (tdir / "manifest.json").exists():
        return True, f"{tdir / 'manifest.json'} exists"
    need(c.split_path, "split")
    export_templates(c.track_set, c.split_path, c.templates, c.model_name, load_callable(c.encoder), c.preproc, c.batch)
    return False, f"-> {tdir}"


def step_eval(c: Ctx) -> Tuple[bool, str]:
    need(c.split_path, "split")
    need(c.templates / c.label / "manifest.json", "templates")
    version = read_json(c.split_path)["version"]
    marker = c.results / c.label / f"{version}__all_methods" / "report.md"   # last file the kit writes for this model
    if marker.exists():
        return True, f"{marker} exists"
    try:
        res = run_all(c.track_set, c.templates / c.label, c.results, c.split_path, models=[c.model_name], compare=False,
                      bins=str(KIT / "configs" / "bins_v3.yaml"), device=c.device)
        comparison = build_model_comparison(c.results, version)  # every evaluated model of this work dir
    except ValueError as e:
        raise SystemExit(f"eval: {e}")
    return False, f"{len(res['results'])} model(s) evaluated, comparison {comparison}"


def step_events(c: Ctx) -> Tuple[bool, str]:
    need(c.templates / c.label / "manifest.json", "templates")
    gates = {"gate_radius_px": c.gate_radius_px, "gate_road_m": c.gate_road_m, "gate_road_speed_mps": c.gate_road_speed_mps}
    if (c.events / "report.md").exists():
        old = yaml.safe_load((c.events / "config.yaml").read_text(encoding="utf-8")) if (c.events / "config.yaml").exists() else {}
        diff = {k: (old.get(k), v) for k, v in gates.items() if old.get(k) != v}
        if diff:
            raise SystemExit(f"events: {c.events} exists with other gate options (old, new): {diff}. The old report is kept and "
                             f"would not match: use a new --work, or run problem_extractor.event_eval standalone with a new --out")
        return True, f"{c.events / 'report.md'} exists"
    r = event_eval.run(c.track_set, c.templates / c.label, c.events, c.gate_radius_px, c.gate_road_m,
                       gate_road_speed=c.gate_road_speed_mps)
    return False, f"{r['n_problems']} problems, {event_eval.headline(r)} -> {c.events}"


def step_temporal(c: Ctx) -> Tuple[bool, str]:
    need(c.templates / c.label / "manifest.json", "templates")
    opts = {"max_lag": c.max_lag, "t_step": c.t_step, "gate_m": c.gate_road_m, "gate_speed_mps": c.gate_road_speed_mps,
            "d_bin_edges": sorted(float(x) for x in c.d_bins)}
    extra = {}
    if c.temporal_problems_only:        # t_step is ignored in this mode: not compared
        del opts["t_step"]
        opts.update(problems_only=True, queries=c.temporal_queries, sheets=c.temporal_sheets,
                    sheet_queries=c.temporal_sheet_queries, max_sheets=c.temporal_max_sheets)
        extra = {"problems_only": True, "queries": c.temporal_queries, "sheets": c.temporal_sheets,
                 "sheet_queries": c.temporal_sheet_queries, "max_sheets": c.temporal_max_sheets,
                 "videos_dir": Path(c.cfg["videos_dir"]).resolve() if c.cfg.get("videos_dir") else None,
                 "annotation_dir": Path(c.cfg["annotation_dir"]).resolve() if c.cfg.get("annotation_dir") else None}
    if (c.temporal / "report.md").exists():
        old = yaml.safe_load((c.temporal / "config.yaml").read_text(encoding="utf-8")) if (c.temporal / "config.yaml").exists() else {}
        diff = {k: (old.get(k), v) for k, v in opts.items() if old.get(k) != v}
        if diff:
            raise SystemExit(f"temporal: {c.temporal} exists with other options (old, new): {diff}. The old report is kept and "
                             f"would not match: use a new --work, or run problem_extractor.temporal_eval standalone with a new --out")
        return True, f"{c.temporal / 'report.md'} exists"
    r = temporal_eval.run(c.track_set, c.templates / c.label, c.temporal, max_lag=c.max_lag, t_step=c.t_step,
                          gate_m=c.gate_road_m, gate_speed=c.gate_road_speed_mps, d_bins=c.d_bins, **extra)
    return False, f"{temporal_eval.headline(r)} -> {c.temporal}"


def step_recovery(c: Ctx) -> Tuple[bool, str]:
    need(c.templates / c.label / "manifest.json", "templates")
    opts = {"post_frames": c.recovery_post_frames, "history_window": c.recovery_history_window, "parts": c.recovery_parts,
            "per_part": c.recovery_per_part, "queries": c.recovery_queries, "gate_m": c.gate_road_m, "gate_speed_mps": c.gate_road_speed_mps,
            "sheets": c.recovery_sheets, "max_sheets": c.recovery_max_sheets}
    if (c.recovery / "report.md").exists():
        old = yaml.safe_load((c.recovery / "config.yaml").read_text(encoding="utf-8")) if (c.recovery / "config.yaml").exists() else {}
        diff = {k: (old.get(k), v) for k, v in opts.items() if old.get(k) != v}
        if diff:
            raise SystemExit(f"recovery: {c.recovery} exists with other options (old, new): {diff}. The old report is kept and "
                             f"would not match: use a new --work, or run problem_extractor.recovery_eval standalone with a new --out")
        return True, f"{c.recovery / 'report.md'} exists"
    r = recovery_eval.run(c.track_set, c.templates / c.label, c.recovery, post_frames=c.recovery_post_frames,
                          history_window=c.recovery_history_window, parts=c.recovery_parts, per_part=c.recovery_per_part,
                          queries=c.recovery_queries, gate_m=c.gate_road_m, gate_speed=c.gate_road_speed_mps, sheets=c.recovery_sheets,
                          max_sheets=c.recovery_max_sheets,
                          videos_dir=Path(c.cfg["videos_dir"]).resolve() if c.cfg.get("videos_dir") else None,
                          annotation_dir=Path(c.cfg["annotation_dir"]).resolve() if c.cfg.get("annotation_dir") else None)
    return False, f"{recovery_eval.headline(r)} -> {c.recovery}"


def run(c: Ctx, steps: List[str]) -> None:
    check_out_dir(c.out)
    check_out_dir(c.work)
    c.work.mkdir(parents=True, exist_ok=True)
    for name in (s for s in STEPS if s in steps):
        skipped, msg = getattr(sys.modules[__name__], f"step_{name}")(c)
        print(f"[{name}] {'skipped: ' if skipped else 'done: '}{msg}", flush=True)
    print("\nPaths")
    print(f"  track set:          {c.track_set}")
    print(f"  split:              {c.split_path}")
    print(f"  comparison report:  {c.results / ('comparison_' + SPLIT_VERSION) / 'report.md'}")
    print(f"  per-video reports:  {c.results / c.label / SPLIT_VERSION / 'per_video'}/<video>/report.md")
    print(f"  events report:      {c.events / 'report.md'}")
    print(f"  event sheets:       {c.events / 'sheets'}/<video>/index.md")
    print(f"  temporal report:    {c.temporal / 'report.md'}")
    if c.temporal_problems_only and c.temporal_sheets:
        print(f"  lag sheets:         {c.temporal / 'sheets'}/<video>/index.md")
    print(f"  recovery report:    {c.recovery / 'report.md'}")
    if c.recovery_sheets:
        print(f"  recovery sheets:    {c.recovery / 'sheets'}/<video>/index.md")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="problem_extractor.full_eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--encoder", required=True, help="module:function or path/to/file.py:function")
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--work", required=True, type=Path, help="work folder (split, templates, results, events); outside the git repository")
    ap.add_argument("--device", default=None, choices=["cpu", "cuda"], help="default: REID_DEVICE from the environment, else cpu")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--preproc", default="letterbox", choices=["letterbox", "unpad_stretch"])
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--gate-radius-px", type=float, default=100.0, help="events: motion gate")
    ap.add_argument("--gate-road-m", type=float, default=3.0, help="events and temporal: road / distance gate, base distance (m)")
    ap.add_argument("--gate-road-speed-mps", type=float, default=40.0,
                    help="events and temporal: gate speed (m/s) times the frames (events: since the last query crop; temporal: the lag) / fps")
    ap.add_argument("--max-lag", type=int, default=60, help="temporal: largest lag k (frames)")
    ap.add_argument("--t-step", type=int, default=1, help="temporal: use every s-th frame T")
    ap.add_argument("--d-bins", type=float, nargs="+", default=[1.0, 2.0, 5.0, 10.0, 20.0], help="temporal: d-bin edges (m)")
    ap.add_argument("--temporal-problems-only", action="store_true",
                    help="temporal: only the frames of the swap / switch problems (--t-step ignored); output in <work>/temporal_problems/")
    ap.add_argument("--temporal-queries", choices=["involved", "all"], default=None,
                    help="with --temporal-problems-only: involved (default) = crops at T-k of the problem's hypotheses, all = every crop at T-k")
    ap.add_argument("--temporal-no-sheets", action="store_true", help="with --temporal-problems-only: no per-problem sheets")
    ap.add_argument("--temporal-sheet-queries", type=temporal_eval.positive_int, default=None,
                    help="with --temporal-problems-only: queries per involved hypothesis on a sheet (default 6)")
    ap.add_argument("--temporal-max-sheets", type=temporal_eval.positive_int, default=None,
                    help="with --temporal-problems-only: write at most this many sheets")
    ap.add_argument("--recovery-post-frames", type=temporal_eval.positive_int, default=10, help="recovery: frames after the event used as queries")
    ap.add_argument("--recovery-history-window", type=temporal_eval.positive_int, default=60, help="recovery: history = frames T-window .. T-1")
    ap.add_argument("--recovery-parts", type=temporal_eval.positive_int, default=3, help="recovery: groups of a track's history (3 = start / mid / end)")
    ap.add_argument("--recovery-per-part", type=temporal_eval.positive_int, default=2, help="recovery: sampled crops per group")
    ap.add_argument("--recovery-queries", choices=["involved", "all"], default="involved", help="recovery: post-event crops of the involved or of all hypotheses")
    ap.add_argument("--recovery-no-sheets", action="store_true", help="recovery: no per-problem sheets")
    ap.add_argument("--recovery-max-sheets", type=temporal_eval.positive_int, default=None, help="recovery: write at most this many sheets")
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    a = ap.parse_args(argv)
    if not 0 < a.val_frac < 1:
        ap.error("--val-frac must be between 0 and 1")
    if (a.temporal_queries or a.temporal_no_sheets or a.temporal_sheet_queries or a.temporal_max_sheets) and not a.temporal_problems_only:
        ap.error("--temporal-queries, --temporal-no-sheets, --temporal-sheet-queries and --temporal-max-sheets need --temporal-problems-only")
    device = a.device or os.environ.get("REID_DEVICE", "").strip().lower() or "cpu"
    if device not in ("cpu", "cuda"):
        raise SystemExit(f"device must be cpu or cuda, got {device!r}")
    os.environ["REID_DEVICE"] = device  # the encoders read it
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cfg = load_config(a.config)
    c = Ctx(cfg, a.config, a.encoder, a.model_name, a.preproc, a.batch, device, a.val_frac,
            Path(cfg["out_dir"]).resolve(), a.work.resolve(), a.gate_radius_px, a.gate_road_m, a.gate_road_speed_mps,
            a.max_lag, a.t_step, tuple(a.d_bins), a.temporal_problems_only, a.temporal_queries or "involved", not a.temporal_no_sheets,
            a.temporal_sheet_queries or 6, a.temporal_max_sheets, a.recovery_post_frames, a.recovery_history_window, a.recovery_parts,
            a.recovery_per_part, a.recovery_queries, not a.recovery_no_sheets, a.recovery_max_sheets)
    run(c, a.steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
