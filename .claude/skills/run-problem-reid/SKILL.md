---
name: run-problem-reid
description: Build and evaluate the problem re-ID dataset v2 (swap/switch problems from tracking predictions, eval files and annotation), then run encoder inference and event/pair evaluation on it. Use when asked to run, build, extract, generate, test, or evaluate the problem dataset, the problem re-ID crops, or reid_problem.
---

# Problem re-ID dataset v2: build and evaluate

Paths are relative to the study root (the directory with `problem_extractor/`).
Specification: `docs/PROBLEM_REID_V2.md`. Background: `docs/PROBLEM_PIPELINE.md`.

## 1. Check the code

```bash
.venv/bin/python -m unittest discover -s problem_extractor/tests -t .
```
Expected last line: `OK` (113 tests when this was written; the 787
expectation test runs only when `/tmp/pe_full_out` exists and is skipped otherwise).

## 2. Build the problem set

Copy the template config and set the paths for the machine:

```bash
cp configs/problem_extractor.yaml /tmp/pe_run.yaml   # then edit the paths below
```

Keys that must point at real folders:
- `eval_all`: folder with `<id>_vehicle.*.txt` eval files (`swaps`, `significant_switchs`,
  `list_associations`, `track`).
- `tracking_dir`: folder with `<id>/<id>.txt` (107-column tracking format).
- `videos_dir`: folder with the video files, found by id (`<id>.mp4`, `.avi` or `.mov`).
  `null` = no crops are written.
- `annotation_dir`: folder with `<id>.xml` (CVAT 1.1). `null` = all crops unlabelled.
- `out_dir`: outside the git repository.
- `frame_base`: `0` for the example (tracking and eval numbering agree). Confirm on each new server.

Dry run first (writes `problems.json` and summaries only, no crops):

```bash
.venv/bin/python -m problem_extractor --config /tmp/pe_run.yaml --dry_run
```
Expected on the example: `problems=31 by_type={'swap': 18, 'switch': 5, 'miss_cov': 2, 'miss_init': 0, 'miss_ss': 2, 'precision': 4}`.
Switch problems get frames and crops (see the switch rule under Definitions).

Full run (writes crops and `problem_set_v2/videos/<id>/meta.json`):

```bash
.venv/bin/python -m problem_extractor --config /tmp/pe_run.yaml
```
Check: `<out_dir>/problem_set_v2/videos/<id>/meta.json` exists, and `<out_dir>/problem_set/` does
not (v2 is the default).

## 2b. One command: run_all.sh

```bash
bash .claude/skills/run-problem-reid/run_all.sh <your_config.yaml> <encoder> <results_dir>
```
Runs the unit tests, the dry run, the full build and `reid_problem` (`--device cpu`), in that order.
`<results_dir>` must be a new folder: the script refuses one that already has `SUMMARY.txt`, `logs/` or `reid/`,
and deletes nothing. Python is `$PYTHON` if set, else `<repo>/.venv/bin/python` if it exists, else `python3`
(the choice is printed). Without git the commit line reads `unknown (not a git checkout)`.
Full output goes to `<results_dir>/logs/{tests,dry_run,build,reid}.log`, the last line of each step is
printed, the evaluation is in `<results_dir>/reid/`, and `<results_dir>/SUMMARY.txt` lists the commit,
config, encoder, the three step lines (dry run, build, reid), the switch counts (with a frame, with a "no box" note) and the
identity mismatches from `problems/summary.json`. `SKIP_TESTS=1` skips the tests. The script refuses an
`out_dir` inside the git repository (checked with `git rev-parse`) and stops at the first failing step,
naming it. Verified on this machine only (example paths, not portable): `/tmp/pe_full_out2.yaml` (a copy of
`/tmp/pe_example_full.yaml` with a fresh `out_dir`), the encoder `/tmp/pe_dummy/dummy_hist.py:encode` and the
results dir `/tmp/run_logs_check2` (a new folder). Replace them with your own config, encoder and results folder.

## 3. Encoder inference and evaluation

```bash
.venv/bin/python -m problem_extractor.reid_problem \
  --dataset <out_dir>/problem_set_v2 \
  --encoder <module:function or path/to/file.py:function> \
  --out <results_dir>
```
Options: `--gate-radius-px` (default 100, the motion gate), `--batch` (default 64),
`--device cpu|cuda` (default: `REID_DEVICE` from the environment, else `cpu`; `cpu` hides CUDA, `cuda` keeps
`CUDA_VISIBLE_DEVICES` as set, e.g. `CUDA_VISIBLE_DEVICES=2` picks the GPU).

Outputs in `<results_dir>`: `report.md` (tables and definitions), `event_results.csv` (one row
per problem), `metrics.json`, `config.yaml` (the exact settings), `embeddings.npz`.

The embedding cache is tied to the encoder spec, the dataset path and a hash of every `meta.json`. Use a new `--out`
for a new encoder or a rebuilt dataset; the run refuses to reuse a cache made by another one.

Verified on the example with a stand-in encoder (a 4x4x4 colour histogram, for the pipeline only):
```bash
.venv/bin/python -m problem_extractor.reid_problem --dataset /tmp/pe_full_out/problem_set_v2 \
  --encoder /tmp/pe_dummy/dummy_hist.py:encode --out /tmp/pe_reid_787 --device cpu
```
Last line: `queries=26 scored=1 top1_mean_ungated=0.0 top1_mean_gated=1.0 pair_auc=0.6584645669291339`
(stand-in encoder re-created after the scratch wipe; the numbers are for the pipeline check only).

## 3b. Whole dataset: full_eval (track set, kit evaluation, swap/switch events)

Contract: `docs/FULL_EVAL.md`. One resumable command: crops every tracked box of every video once, encodes once, runs the
kit evaluation (per-video / per-site / global reports) and the swap/switch event evaluation from the same templates.

```bash
.venv/bin/python -m problem_extractor.full_eval --config <yaml> --encoder <module:function or file.py:function> \
  --model-name <name> --work <new folder outside the repo> [--device cpu|cuda] [--batch 64] \
  [--preproc letterbox|unpad_stretch] [--val-frac 0.2] [--gate-radius-px 100] [--gate-road-m 3] [--gate-road-speed-mps 40] \
  [--max-lag 60] [--t-step 1] [--d-bins 1 2 5 10 20] [--steps problems tracks split templates eval events temporal]
```
- The config is the same yaml as section 2 (`videos_dir`, `annotation_dir`, `calibration_dir` and `out_dir` must be set).
  `problems_dir`, if set, is read as it is (never written); else `<out_dir>/problems` is written.
- Steps: `problems` (problems.json, no crops), `tracks` (`<out_dir>/track_set`; an unfinished one, without `summary.json`, is
  resumed), `split` (every eligible video is in validation or test; needs at least 2 eligible videos, else it stops and lists
  why each video is not eligible), `templates`, `eval` (kit `run_all`), `events` (`event_eval`), `temporal` (`temporal_eval`, section 4b of the contract: crop at T-k against the crops at T, per lag and distance bin, all videos; output `<work>/temporal/<model>__<preproc>/`; reuses `--gate-road-m` / `--gate-road-speed-mps` as its distance gate; its last line gives the ungated cross_track AUC and top-1 at lag 1 and the last lag, with the gated top-1 only as a diagnostic; `--d-bins` is passed through too, and the report lists median own-track speed and fps per video and warns when the gate speed is below the median speed). A step whose output exists is
  skipped and says so; rerun the same command to resume. Nothing is deleted or overwritten.
- Several models can share one `--work`: run the command again with another `--encoder` / `--model-name`. The split is shared,
  templates, kit results (`results/<model>__<preproc>/v1/`) and events (`events/<model>__<preproc>/`) are per model, and
  `results/comparison_v1/` is rebuilt over every evaluated model.
- Work and out_dir inside a git repository are refused. `--device` sets `REID_DEVICE` and goes to the kit evaluation.
- Output paths are printed at the end: `<work>/results/comparison_v1/report.md`, per-video reports
  `<work>/results/<model>__<preproc>/v1/per_video/<video>/report.md`, `<work>/events/<model>__<preproc>/report.md` and its
  `sheets/<video>/index.md`.
- Event definition (`docs/FULL_EVAL.md` section 4, differs from the `reid_problem` scope): query = the crops of an involved
  hypothesis in `[T - window, T - 1]` (never the crop at T). Gallery = the crops at frame T, in three scopes computed in every
  run: `minus_own` (headline: every hypothesis at T except the query's own), `all` (own included: inflated by the tracker's
  own continuation, reported only) and `others` (hypotheses not in `hypo_ids`, the 5b scope). Gates (full tables for
  `minus_own`): motion (100 px around the Kalman box) and road (`3 m + 40 m/s * (T - last query frame) / fps`, both
  untuned). Every rate in the report shows its n. The final printed line is the `minus_own` headline. The window is
  `window_frames` of meta.json (`--window` overrides; 60 only if both are missing, and the report says so).
- A second `full_eval` run with other gate options on the same `--work` and model stops (the old events report would not
  match): use a new `--work`, or run `event_eval` standalone with a new `--out`.
- Event evaluation alone: `python -m problem_extractor.event_eval --dataset <out_dir>/track_set --templates
  <work>/templates/<model>__<preproc> --out <new folder> [--window N] [--gate-radius-px 100] [--gate-road-m 3]
  [--gate-road-speed-mps 40] [--topk 5] [--no-sheets]`. Outputs: `report.md`, `event_results.csv` (columns per scope, plus
  `own_at_T_is_positive`, `top1_is_own`), `per_video.csv` (with totals per split set), `metrics.json`, `config.yaml`, `sheets/`.
- Temporal evaluation alone: `python -m problem_extractor.temporal_eval --dataset <out_dir>/track_set --templates
  <work>/templates/<model>__<preproc> --out <new folder> [--max-lag 60] [--t-step 1] [--d-bins 1 2 5 10 20] [--gate-m 3]
  [--gate-speed-mps 40] [--no-plots]` (see the `full-eval-temporal` skill). A second `full_eval` run with other temporal options on the
  same `--work` and model stops, like the events step.
- Check with the stand-in encoder (a 4x4x4 colour histogram, pipeline only): the pair AUC must be high on the synthetic
  integration data; it says nothing about a real encoder.

## Definitions used by the evaluation (fixed by the user)

- Switch problem (K, h1, h2): K is a ground-truth id (annotation numbering), never a frame and never
  shifted by `frame_base`. T = first frame of h2 in the tracking file. If h2 has no box, the problem is kept
  with `frame: null`, `note: "switch hypo <h2> has no box"`, and no crops. Otherwise its crops follow the swap
  rules. The GT ids of h1 and h2 are logged with whether K is among them (`switch_gt_mismatches` in
  `problems/summary.json`); a mismatch changes neither the frame nor the labels.
- Query = the history crops of one swap/switch problem at or before the event frame T.
- Gallery = the candidate crops of the same problem at frame T. Nothing is pooled across problems.
- Pair = (query crop, gallery crop). Positive when both have the same non-null identity; negative when
  both are non-null and different; excluded when either is null.
- Query identity = most frequent crop identity among its query crops (ties to the smaller id).
- Motion gate: candidate box centre within `--gate-radius-px` of the track's `kalman_pred_box`.
  A null prediction is ungated; a gate that removes every candidate counts as a miss.
- "Lost" is **any gap in the window** (not the per-crop rule of the contract). It is labelled so in the report.
- Preprocessing: letterbox only (the crops as stored).

## Gotchas

- **The example has no real video.** The 787 crops come from a synthetic video
  (`/tmp/pe_test/videos/787.mp4`, grey, drawn boxes; this machine only). Re-create it with the same size (1920x1080, the real 787 frame size)
  or point `videos_dir` at the real videos.
- **The example cannot measure re-ID accuracy.** Only 1 of 26 queries has a same-identity
  candidate on 787. Use a real dataset with reappearing vehicles before reading the metrics.
- **Switch K is not a frame.** On 787 all 5 switches are logged as mismatches (K is not among the GT ids
  of h1 or h2). Relative to the annotation id the hypos overlap: K is +1 for 64 (65), 69 (70) and 85 (86),
  and +2 for 93 (95) and 105 (107). The K to
  annotation mapping is open (`docs/PROBLEM_REID_V2.md` section 6 item 0).
- **Real encoders have not been run.** TransReID cannot load its checkpoint (input-size and SIE
  decisions are open). The example numbers come from the stand-in encoder only.
- **Motion box is often null.** It needs two contiguous boxes before the event; many swap hypotheses
  have only one.
- **Tracker velocity columns are not used for prediction.** They predict worse than the last box on
  787. The stored `velocity` per crop is the raw tracker value.
- **Keypoints:** a crop has 31 keypoints; `visible` is the visibility flag != 0.

## Troubleshooting

| symptom | fix |
|---|---|
| `ValueError: ... was made for '<old>', not '<new>'` | use a new `--out` for the new encoder, or after the dataset was rebuilt (the key includes a hash of every `meta.json`) |
| `no crops in ... (empty problem set)` | the full run was not done (`--dry_run` writes no crops), or `videos_dir` is null or wrong |
| `ids_without_eval` / `ids_eval_without_prediction` in `summary.json` | an id is missing from one side; check the folder names |
| `--device` rejected | only `cpu` and `cuda` are accepted |
