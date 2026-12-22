---
name: full-eval-temporal
description: Run only the temporal (lag) evaluation from existing kit templates (all frames, or only the swap/switch problem frames): can the crop at frame T-k be matched to the crops at frame T, per lag and per distance between the vehicles. Use when asked to re-run, tune, or read the temporal evaluation, temporal_eval, the lag curves, or the distance gate.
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
Problems only (T = the frames of the swap and switch problems, as a real-time re-linker would match); `--queries all` instead of
`involved` uses every crop at T-k as a query, and `--videos-dir` / `--annotation-dir` (both, the values of the config) add the
context panel on the sheets:
```bash
python -m problem_extractor.temporal_eval \
  --dataset /home/Raid/Data/fe_out/track_set \
  --templates /home/Raid/Data/fe_work/templates/transreid__letterbox \
  --out /home/Raid/Data/fe_work/temporal_problems_manual \
  --problems-only --queries involved \
  --videos-dir <videos_dir from the config> --annotation-dir <annotation_dir from the config>
```
Sheets (on by default in this mode; `--no-sheets`, `--sheet-queries 6`, `--max-sheets N`): see Sheets below. `--queries involved` (default): queries = the crops at T-k of the hypotheses in the problem's `hypo_ids`; `all`: every crop at T-k.
`--t-step` is ignored; videos without a swap/switch problem are skipped and listed. Through `full_eval` (writes to
`<work>/temporal_problems/<model>__<preproc>/`, own skip marker; the sheets get `videos_dir` / `annotation_dir` from the config;
options `--temporal-queries involved|all`, `--temporal-no-sheets`, `--temporal-sheet-queries 6`, `--temporal-max-sheets N`, all part
of its rerun check):
```bash
python -m problem_extractor.full_eval --config <config yaml> --encoder <module:function> --model-name transreid \
  --work /home/Raid/Data/fe_work --steps temporal --temporal-problems-only
```
Gate options: **standalone `--gate-m` / `--gate-speed-mps`; `full_eval` uses `--gate-road-m` / `--gate-road-speed-mps`** (the same gate).

`--out` must be a **new** folder (an existing `report.md` is refused). Options: `--max-lag 60`, `--t-step 1` (every s-th frame T),
`--d-bins 1 2 5 10 20` (edges in m; also a `full_eval` option and part of its rerun check), `--gate-m 3 --gate-speed-mps 40` (distance gate: `d <= gate_m + gate_speed_mps * k / fps`),
`--no-plots`. Every video is processed alone (one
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

Problems-only mode adds: `per_problem_lag.csv` (one row per query: video, set, problem, type, T, lag, hypothesis, per scope n gallery,
has positive, top-1, rank / d / cosine of the best positive, cosine of the best negative), a `type` column (swap, switch, both) in
the lag / d-bin / cell / set / video tables, the report section "Problems: lag table" (lags 1 2 5 10 20 30 45 60 per type: problems,
queries, scored queries, pos / neg, AUC, top-1; `*` = fewer than 20 positives or negatives), the list of problems without a query,
and `auc_vs_lag.png` / `top1_vs_lag.png` with one panel per type (`cross_track` is the headline). `involved`: one block per problem, so a crop involved in two problems counts once per problem and pooled numbers weight a T by the
number of problems with involved queries there. `all`: each distinct T is scored once; a T shared by a swap and a switch counts for
both types and once in `both`, and its rows carry `p1;p5` / `swap;switch`. AUC curves leave out lags with < 20 positives or negatives,
top-1 curves lags with < 5 scored queries (x axis 1..max-lag). With a few hundred problems many lags have few positives: read the n.

## Sheets (problems-only mode)

`<out>/sheets/<video>/<problem_id>.jpg` + `index.md` (best rank of the best positive per scope, equal to the csv): rows = up to 6
queries (crops at T-k) of each involved hypothesis, columns = every crop at T (sorted by hypothesis id; involved ones framed orange),
cell = cosine, border green positive / red negative / grey unknown GT, dotted + `own` = the query's own hypothesis, thick + `top1` =
best cosine without own (cross_track, bold red number = a negative), `a` = top-1 of scope all. With `--videos-dir` and
`--annotation-dir` (full_eval passes the config values) a panel shows frame T with the predicted boxes (solid, `h<id>`) and the
annotation boxes (dashed, `GT<id>`); without them the sheet says so. A gallery of more than 16 crops is split in parts of 16 columns
(`<problem>.jpg`, `<problem>_p2.jpg`, ...; part 1 = involved hypotheses first, then the columns with the highest cosine over the rows; the
marks, ranks and the row text "top1 in cross p2" refer to the whole gallery; `index.md` lists the parts). Tiles are never smaller than 80 px.
`--max-sheets` reports how many sheets were dropped by the cap. Contract: `docs/FULL_EVAL.md` 4b.2.
No sheet written (`--no-sheets`, no `--problems-only`, write errors, ...): report and stdout say `no sheets written, reason: ...`.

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

## After the swap fix (`problems_version` 2): old outputs are wrong

A swap's T is now the first frame with the new label (the swaps file has two entries per event, last old frame and first new frame). An
temporal output made on a track set from before that has swap problems at the wrong frame (half of them without a label change). The report line
`Check from the labels: events whose labels do not change at T: n (ids ...)` names them; `N swap problems have no event_check` means the track set is old.
Migrate without new crops or templates (sequence in `full-eval-run`, "Old track set"): regenerate the problems (`python -m problem_extractor --config <yaml> --dry_run`),
`python -m problem_extractor.track_dataset --config <yaml> --refresh-events`, then delete `<work>/temporal/<model>__<preproc>` and `<work>/temporal_problems/<model>__<preproc>` and rerun the step (full_eval stops with `track set changed since this report: delete <dir> and rerun` while an old report is there)
(`python -m problem_extractor.full_eval ... --steps temporal [--temporal-problems-only]`, or this script with a new `--out`). The templates are not recomputed.
