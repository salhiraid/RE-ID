---
name: full-eval-temporal
description: Run only the temporal (lag) evaluation from existing kit templates: can the crop at frame T-k be matched to the crops at frame T, per lag and per distance between the vehicles. Use when asked to re-run, tune, or read the temporal evaluation, temporal_eval, the lag curves, or the distance gate.
---

# Temporal (lag) evaluation alone

Needs a finished `full-eval-run` for the model (templates exist). Run from the repo root. Contract: `docs/FULL_EVAL.md` section 4b.

```bash
python -m problem_extractor.temporal_eval \
  --dataset /home/Raid/Data/fe_out/track_set \
  --templates /home/Raid/Data/fe_work/templates/transreid__letterbox \
  --out /home/Raid/Data/fe_work/temporal_lag30 \
  --max-lag 30 --t-step 2
```
`--out` must be a **new** folder (an existing `report.md` is refused). Options: `--max-lag 60`, `--t-step 1` (every s-th frame T),
`--d-bins 1 2 5 10 20` (edges in m; also a `full_eval` option and part of its rerun check), `--gate-m 3 --gate-speed-mps 40` (distance gate: `d <= gate_m + gate_speed_mps * k / fps`),
`--no-plots`. In `full_eval` the gate comes from `--gate-road-m` / `--gate-road-speed-mps`. Every video is processed alone (one
matrix product per frame T; about a second per video of a few thousand crops on CPU) and a `[temporal] <video> ...` line with its
time is printed.

## Outputs (in `--out`)

- `report.md`: lag table (lags 1 2 5 10 20 30 45 60) for scopes `all` and `cross_track`, d-bin table, totals per split set, counts,
  skipped videos (no template), definitions.
- Per video: median own-track speed (m/s), the fps used and its source; a WARNING line (also on stderr) when the median speed is
  above `--gate-speed-mps`, meaning the gate is tighter than the vehicles move: check the video fps (a wrong fps makes the gate and
  the speed meaningless).
- Gate diagnostic table: per lag, scored queries whose positives were all gated out / only some gated out.
- `per_lag.csv`, `per_dbin.csv`, `per_cell.csv` (lag x d-bin), `per_video.csv`, `per_set.csv`, `metrics.json`, `config.yaml`.
- `plots/`: `auc_vs_lag.png`, `top1_vs_lag.png`, `positive_rate_vs_d.png`, `heatmap_auc_lag_x_d.png` (grey = fewer than 20
  positives or negatives), `score_distributions.png`; `plots/per_video/<video>.png`.

## Reading notes

- Query = every crop at T-k; gallery = every crop at T of the same video. Pairs are labelled by the per-crop `identity_id`
  (null excluded). `cross_track` removes the gallery crops of the query's own hypothesis (the re-link situation); `all` keeps them
  and is inflated by the tracker's own continuation. Headline: `cross_track`.
- d = metres between `position_road_m` of the two crops; `unknown` when either position is not reliable (not gated).
- Small d and small lag are easy by physics; the hard negatives are the vehicles close by. Compare AUC with the positive rate and
  read n (pos / neg / scored queries) before any value; TAR@FAR 1 % shows only with >= 100 negatives.
- Scores are accumulated in 2000-bin histograms on [-1, 1]: AUC and TAR are exact to about 0.001, top-1 is exact.
- Top-1 is per query and reported per lag and overall, not per d-bin. The headline is the **ungated** cross_track AUC / top-1; the
  distance gate is an untuned diagnostic: a query whose candidates or positives are all gated out is a miss (n is unchanged), ties go
  to the lowest hypothesis id.
