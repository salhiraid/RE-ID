---
name: full-eval-run
description: Run the full-dataset evaluation for one encoder (TransReID, CLIP-ReID, OSNet): problems, crops of every box, split, templates, kit evaluation, event evaluation and temporal (lag) evaluation in one resumable command; also adds a second model to the same work folder. Use when asked to run, launch, or add a model to the full evaluation or full_eval.
---

# Full evaluation: run one model

Run from the repo root with the venv active (`full-eval-setup` first). One command per model, the **same `--work` for all models**.

```bash
python -m problem_extractor.full_eval --config <yaml> --encoder <module:function> --model-name <name> \
  --work <work> --device cuda --batch 64
```

## Models

```bash
# TransReID
export REID_WEIGHTS=$PWD/models/<transreid_veri>.pth REID_REPO=$PWD/external/TransReID
CUDA_VISIBLE_DEVICES=2 python -m problem_extractor.full_eval --config /home/Raid/Data/fe_config.yaml \
  --encoder encoders.transreid:encode --model-name transreid --work /home/Raid/Data/fe_work --device cuda --batch 64

# CLIP-ReID (CNN checkpoint; the ViT checkpoint needs configs/veri/vit_prom.yml, not set up)
export REID_WEIGHTS=$PWD/models/clipreid_veri_cnn.pth REID_REPO=$PWD/external/CLIP-ReID
CUDA_VISIBLE_DEVICES=2 python -m problem_extractor.full_eval --config /home/Raid/Data/fe_config.yaml \
  --encoder encoders.clipreid:encode --model-name clipreid --work /home/Raid/Data/fe_work --device cuda --batch 64
```
`REID_WEIGHTS` and `REID_REPO` must belong to the same model (a mismatch gives a missing-config error).

## What happens

Steps: `problems` -> `tracks` -> `split` -> `templates` -> `eval` -> `events` -> `temporal` -> `recovery`. A finished step is skipped and says so; nothing is
deleted or overwritten. The second model reuses problems, tracks and split; its templates, kit results and events are new, and
`results/comparison_v1` is rebuilt over all models. A crashed track build resumes on the same command.

Options: `--preproc letterbox|unpad_stretch` (default letterbox), `--val-frac 0.2`, `--holdout-videos <file>` (video ids used for training, kept out of the split), `--steps <subset>`, and the event gates
`--gate-radius-px 100 --gate-road-m 3 --gate-road-speed-mps 40`, and for the temporal step `--max-lag 60 --t-step 1 --d-bins 1 2 5 10 20` (it reuses
`--gate-road-m` / `--gate-road-speed-mps` as its distance gate). Rerunning with different gates or temporal options stops with a message (use a new
`--work`, or `full-eval-events` / `full-eval-temporal`). `--temporal-problems-only [--temporal-queries involved|all]` runs the temporal step at the swap/switch frames only (output `<work>/temporal_problems/<model>__<preproc>/`, `--t-step` ignored; details in `full-eval-temporal`). The `recovery` step (post-event re-link: do the 10 frames after a swap/switch match the history before T, how many tracker errors are corrected or harmed) writes `<work>/recovery/<model>__<preproc>/`; options `--recovery-post-frames/-history-window/-parts/-per-part/-queries/-no-sheets/-max-sheets`; details in `full-eval-recovery`.

Last line of the run: `[events] done: ... scope=minus_own queries=.. scored=.. top1_mean_none=.. pair_auc=..`.
The `recovery` step prints `[recovery] done: tracker_acc=.. reid_top1=.. corrected=.. harmed=.. net=.. n_scored=..`. The temporal step prints `[temporal] done: cross_track auc_lag1=.. top1_lag1=.. auc_lag60=.. top1_lag60=.. (gated top-1, diagnostic: ...)` (ungated is the headline).
Then read the results with `full-eval-results`.

## Old track set (built before `problems_version` 2): refresh the events, no new crops

Symptom: `full_eval` stops with "track set ... written before problems_version 2" (or a swap sheet shows the same prediction id and GT before and
after the event). The swap problems were one per swaps-file entry (the "last old frame" ones have no label change at T). Crops and templates stay valid;
only the events change. Same config yaml, `<work>` and `<model>__<preproc>` as the original run:

```bash
git pull
python -m problem_extractor --config <yaml> --dry_run               # 1. new problems.json (writes <out_dir>/problems; with problems_dir set, copy it there)
python -m problem_extractor.track_dataset --config <yaml> --refresh-events   # 2. events / problems / summary of every meta.json; prints the event_check counts
rm -rf <work>/events/<model>__<preproc> <work>/temporal/<model>__<preproc> <work>/temporal_problems/<model>__<preproc> <work>/recovery/<model>__<preproc>   # 3. per model
python -m problem_extractor.full_eval --config <yaml> --encoder <module:function> --model-name <model> --work <work> --device cuda \
  --steps events temporal recovery [--temporal-problems-only]       # 4. templates, split and kit results are reused
```
Step 2 can also be `full_eval ... --refresh-events` (it refreshes first and lists the old report folders; it does not delete them, so do
step 3 before the steps run). A step whose old report exists after a refresh stops with `track set changed since this report: delete <dir> and rerun`. Check the printed line
`swap events: N, label change confirmed: N, no change: 0, unlabelled: ..`: `no change` lists swap problems whose labels do not change at T.
Details: `docs/FULL_EVAL.md` section 3.3.

## Failures

| symptom | fix |
|---|---|
| split stops listing reasons | fewer than 2 eligible videos (needs >= 2 tracklets with >= 2 crops and >= 20 crops per video) |
| a video fails with "video frame is WxH but the calibration expects..." | wrong video or calibration for that id |
| `could not import ... REID_REPO` or a missing config file | `REID_REPO`/`REID_WEIGHTS` point at the other model |
| CUDA not available | `CUDA_VISIBLE_DEVICES` and `python -c "import torch; print(torch.cuda.is_available())"` |
| refuses a work/out dir | it is inside a git repository; use a folder outside |
