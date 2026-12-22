# Full-dataset evaluation with the eval kit, plus swap/switch event evaluation

**Status:** v0.8 contract. Scope: `problem_extractor/track_dataset.py` (events in the metadata),
`problem_extractor/event_eval.py` (event evaluation from templates), `problem_extractor/temporal_eval.py` (lag evaluation, section 4b) with `problem_extractor/lag_sheets.py` (section 4b.2),
`problem_extractor/recovery_eval.py` (post-event recovery evaluation, section 4c) with `problem_extractor/recovery_sheets.py`,
`problem_extractor/full_eval.py` (one command).
Builds on `docs/PROBLEM_REID_V2.md` (formats, labels, switch rule) and `reid_eval_kit/` (templates, split, evaluation).

## 1. Goal

1. Crop **every** tracked box of **every** frame of **every** video (the track set), with per-crop metadata: GT identity
   (annotation IoU), keypoint visibility, 3D road position, occlusion, **and the problem events the crop belongs to**.
2. Encode the whole track set **once** and write **kit templates** (`reid_eval_kit/TEMPLATE_FORMAT.md`).
3. Evaluate the whole dataset with the kit (`run_eval.py`): video separation (validation / test split by video), per-video,
   per-site and global reports, match sheets.
4. Evaluate the **problem events** (swap, switch) from the same templates: per event, the history of each involved track
   against all detections at the event frame T, with the motion gate and the 3D road gate, plus per-event sheets per video.

Nothing is encoded twice: the problem crops of `problem_set_v2` are not needed for this path (only `problems.json`).

## 2. Pipeline (one command, resumable)

```
python -m problem_extractor.full_eval --config <yaml> --encoder <module:function> --model-name <name> --work <dir> \
    [--device cuda|cpu] [--batch 64] [--preproc letterbox|unpad_stretch] [--val-frac 0.2] [--steps ...] [--gate-radius-px 100] [--gate-road-m 3] [--gate-road-speed-mps 40] \
    [--max-lag 60] [--t-step 1] [--d-bins 1 2 5 10 20] [--temporal-problems-only [--temporal-queries involved|all]]
```

Steps, in order. A step whose output exists is skipped (a message says so); nothing is ever deleted or overwritten.

| step | what | output |
|---|---|---|
| `problems` | `python -m problem_extractor --dry_run` logic: `problems.json` per video, no crops | `<out_dir>/problems/<id>/problems.json` |
| `tracks` | `track_dataset.run(cfg)` with events | `<out_dir>/track_set/` |
| `split` | kit `build_split` with n_val / n_test derived from the eligible video count | `<work>/split/eval_split_v1.json` |
| `templates` | kit `export_templates` | `<work>/templates/<model>__<preproc>/` |
| `eval` | kit `run_all` (all default variants, per-subset reports, match sheets) | `<work>/results/` |
| `events` | `event_eval` | `<work>/events/<model>__<preproc>/` |
| `temporal` | `temporal_eval` (section 4b); its distance gate uses `--gate-road-m` / `--gate-road-speed-mps`; `--max-lag`, `--t-step`, `--d-bins` are passed through; with `--temporal-problems-only` (v0.6) only the problem frames (4b) | `<work>/temporal/<model>__<preproc>/`, or `<work>/temporal_problems/<model>__<preproc>/` with that flag |
| `recovery` | `recovery_eval` (section 4c): post-event queries against the sampled history; gates from `--gate-road-m` / `--gate-road-speed-mps`; options `--recovery-*` | `<work>/recovery/<model>__<preproc>/` |

`--steps` selects a subset (default: all). A finished `events` or `temporal` folder is skipped only when its `config.yaml` has the same options (gates; `max_lag`, `t_step`, `d_bin_edges`, gate; in the problems-only mode `problems_only`, `queries` and no `t_step`); otherwise the step stops with an (old, new) message (use a new `--work` or the standalone script). The config is the existing `configs/problem_extractor.yaml` plus the keys of section 3.
`--device` sets `REID_DEVICE` (the encoders read it) and is passed to the kit evaluation.

Split rule (video separation): let E = eligible videos (kit criteria). `n_val = min(max(1, round(val_frac * E)), E - 1)` (the test set is never empty; the kit keeps whole sites together, so validation can overshoot), `n_test = E - n_val`
(every eligible video is used; no video is in both sets). If E < 2: stop with a message that lists, per video, why it is not eligible
(`eligible_videos` returns the reasons). The split warns (kit warning, kept) when site-disjoint validation is impossible.

## 3. Track set metadata (changes to `track_dataset.py`)

New config keys: `problems_dir` (default `<out_dir>/problems`; if a video has no `problems.json`, a warning and no events for it),
`split_mixed_tracks` (default true), `min_segment_crops` (default 3). `window_frames` (existing key) is the event window.

### 3.1 Tracks: one tracker hypothesis = one object, unless its labels change

The kit takes **one identity per track**. A hypothesis that follows two GT vehicles (a swap) would put crops of vehicle B in the
track of vehicle A and corrupt the positives of the whole-dataset evaluation. Therefore, with `split_mixed_tracks`:

- Per hypothesis, crops sorted by frame, each with its own label (`identity_id`, null when unlabelled).
- Runs = maximal consecutive crops of the same non-null label. Null-label crops join the previous run (the next run if none before).
- Short runs (v0.2, order independent): while some run is shorter than `min_segment_crops` and more than one run remains, take the
  shortest run (ties: leftmost) and merge it into its longer neighbour (the previous one on a tie; the only neighbour at an end);
  then join neighbouring runs with the same label. A run's length counts its attached unlabelled crops. Crop labels are **not**
  changed (the crop keeps its own `identity_id`).
- One run -> one track, as today. Several runs -> one track per run.

Track fields: `track_id` = `"<hypo>"` for a single run, `"<hypo>_s<k>"` (k = 1, 2, ...) for the runs of a split hypothesis;
`hypo_id` (int, new); `tracklet_id` = `"<video_id>_<track_id>"`; `identity_id` = most frequent label of the run's crops (null when
none); `segment` = `{"index": k, "n_segments": n}` only when split. **`crop_file` stays `crops/<hypo>/<frame>.jpg`** (the files
are not duplicated and not moved). Verify that the kit loader accepts several tracks whose crops live in one folder; if it does not,
stop and report instead of changing the kit.

`meta.json` also gets `"window_frames"` (the config value; the event window) and `"site": "<video_id>"` (the track set has no site information; one site per video keeps the kit's site-level variants from pooling crops across different videos), and: `track_set_version: 2`, `split_mixed_tracks`, `n_hypotheses`, `n_split_hypotheses`.

### 3.2 Events

Per crop, new field `events`: list of `{"problem_id", "type", "role", "event_frame", "offset"}`, where
- `role: "history"` when the crop's hypothesis is in the problem's `hypo_ids` and `event_frame - window <= frame <= event_frame + window`
  (`offset = frame - event_frame`);
- `role: "candidate"` when `frame == event_frame` and the hypothesis is **not** in `hypo_ids`.
Problems with `frame: null` (a switch whose h2 has no box) have no crop events but stay in the list below.

Video level, new field `problems`: one entry per problem of `problems.json`:
```json
{"problem_id": "787_swap_1", "type": "swap", "frame": 265, "hypo_ids": [58, 63], "gt_ids": [26],
 "note": null,
 "history": {"58": {"kalman_pred_box": [x, y, w, h] | null, "lost_frames": [..], "frames_with_box": [..]}}}
```
`history[h]` covers frames in `[T-window, T+window]`: `frames_with_box` = tracking frames with a box (before the crop
rejection of too_small / cut_by_edge), `lost_frames` = frames in the window with no box, between the first and last box of `h`
(any gap), `kalman_pred_box` = `crops.kalman_box(track, frames, T)` on the full tracking of `h` (existing function, motion rule of
`docs/PROBLEM_REID_V2.md` section 4 item 3). Other problem types (`miss_*`, `precision`) are copied with `frame`, `hypo_ids`,
`gt_ids` and no `history` (they are not evaluated here, only listed).

## 4. Event evaluation (`event_eval.py`)

```
python -m problem_extractor.event_eval --dataset <out_dir>/track_set --templates <work>/templates/<model>__<preproc> --out <dir>
    [--gate-radius-px 100] [--gate-road-m 3] [--gate-road-speed-mps 40] [--window 60] [--topk 5] [--no-sheets]
```

Embeddings: read the `<templates>/{validation,test}/<video>.npz` files, joined on `crop_uid` (the template check
`check_alignment` is the kit's; use it). Videos that have problems but no template (not in the split) are listed in the report
(count + ids) and skipped. Crop images for sheets are read from the track set.

Per swap / switch problem with a frame T. **Changed after the audit (v0.2), decided by the lead from the user's stated goal
("match the history of every track at T-N..T-1 against all detections at T")**; it replaces the query/gallery scope of
`docs/PROBLEM_REID_V2.md` section 5b for this evaluation only (`reid_problem` keeps 5b):
- **Query** = one per involved hypothesis h (duplicates in `hypo_ids` counted once): its crops (all its tracks/segments) with
  `T - window <= frame < T` (strictly before T: offset < 0). A hypothesis with no such crop is skipped (reason "no history crop
  before T"; e.g. the new hypothesis h2 of a switch). Query identity = most frequent crop `identity_id` (ties to the smaller id,
  numeric order for numeric ids); none -> skipped ("no identity on history crops before T").
- **Gallery scopes** (v0.3, all computed in every run): crops at frame T of the video's hypotheses, per query:
  `minus_own` (**headline**) = every hypothesis at T except the query's own (the other involved hypothesis stays: a switch's correct
  match is h2 at T); `all` = every hypothesis at T including the query's own (the tracker's own continuation is in the gallery, so
  it is often the top-1 by construction: reported, never the headline); `others` = hypotheses not in `hypo_ids` (the 5b scope).
  Nothing is pooled across problems. The report defines the three scopes. Gate tables (none / motion / road / motion+road) are
  given for `minus_own`; `all` and `others` get one compact table each (no gate and motion gate). `event_results.csv` has columns
  `own_at_T_is_positive` and `top1_is_own` (for `all`). The `--gallery` option does not exist.
- **Pair** = (query crop, gallery crop), positive when both crop `identity_id` are non-null and equal, negative when non-null and
  different, excluded otherwise.
- **Score** of a gallery crop = cosine to the query (variants `mean` = cosine of the mean of unit vectors, `max` = best crop), as
  in `reid_problem.query_score`. Reuse `reid_problem` helpers (`unit`, `query_score`, `centre_dist`, `tar_at_far`, `pct`,
  `exact_auc`) by import; do not copy them.
- **Gates**: `motion` = gallery box centre within `--gate-radius-px` of `kalman_pred_box` (null prediction = not gated);
  `road` = gallery crop `position_road_m` within `--gate-road-m + --gate-road-speed-mps * (T - last_query_frame) / fps` metres of the road position of the query's last crop (the last crop before T; defaults 3 m and 40 m/s, untuned; `fps` = `crop_params.effective_fps`, 30 if missing) (a crop without a
  reliable position on either side = not gated). Report four settings: none, motion, road, motion+road. A gate that removes every
  candidate counts as a miss.
- Metrics per setting: top-1, top-3 over scored queries (a query is scored when the gallery has at least one candidate with the
  query's identity), mean rank of the first positive, pair AUC (exact, with the pair labels), TAR at FAR 1 % (only when at least
  100 negatives, else "n/a"), counts of skipped queries by reason.
- Breakdowns: by problem type, by "lost" (any gap in the window, as in v2), by distance-from-camera bin of the query's last crop
  (`<20 m`, `20-40 m`, `>=40 m`, `unknown`), by keypoint bin of the query's last crop (`BINS` of `reid_problem`), by video, by split set (validation / test; totals are also given per set). Every table cell that is a rate shows its `n`.

Outputs in `--out`: `report.md` (definitions, tables, the list of videos skipped), `event_results.csv` (one row per query),
`per_video.csv`, `metrics.json`, `config.yaml` (exact settings, template dir, manifest hash), and, unless `--no-sheets`,
`sheets/<video_id>/<problem_id>.jpg`: one image per problem, a header (type, T, hypotheses, GT ids, result per gate setting),
one row per query = the history crops (at most 6, evenly spaced up to T, each with its frame offset and label) then the top
`--topk` gallery crops (cosine, label, positive / negative flag, gate status), and `sheets/<video_id>/index.md` listing the
problems. Drawing helpers of `reid_eval_kit/reid_eval/matches.py` may be reused if their signatures fit.

## 4b. Temporal (lag) evaluation (`temporal_eval.py`, v0.4; problems-only mode v0.6)

The kit's per-video evaluation pools every crop of a video. This one asks the tracking question: *can the crop of a track at
frame T-k be matched to the crops at frame T?*, for every frame T and every lag k = 1..N (N = 60), using the templates of
**all** crops (validation and test videos, reported per set and in total).

```
python -m problem_extractor.temporal_eval --dataset <out_dir>/track_set --templates <work>/templates/<model>__<preproc> --out <dir>
    [--max-lag 60] [--t-step 1] [--d-bins 1 2 5 10 20] [--gate-m 3] [--gate-speed-mps 40] [--no-plots]
    [--problems-only [--queries involved|all]]
```
`full_eval` has a step `temporal` (after `events`; output `<work>/temporal/<model>__<preproc>/`; `--max-lag`, `--t-step`, `--d-bins` are options of `full_eval` too, and with `--gate-road-m` / `--gate-road-speed-mps` as `--gate-m` / `--gate-speed-mps` they are compared with the existing `config.yaml` on a rerun).

- **Query** = one crop of one hypothesis (tracker track) at frame T-k (every crop at that frame is a query; "object" = the
  hypothesis at that frame). **Gallery** = all crops at frame T of the same video. One (T, k) pair gives one query-gallery block.
  `--t-step s` uses every s-th frame T (default 1 = every frame). Videos are processed one at a time (memory), pairs accumulated
  as compact arrays per (lag, d-bin) cell.
- **Identity** = the per-crop `identity_id` (not the track identity, so swapped tracks are right); null on either side excludes
  the pair. Positive = same non-null identity, negative = different non-null identity.
- **d** = Euclidean distance in metres between the `position_road_m` of the query crop and of the gallery crop (the 3D ground
  position on the road plane; `unknown` when either position is not reliable). Bins: `<1`, `1-2`, `2-5`, `5-10`, `10-20`,
  `>=20` m, `unknown` (`--d-bins` gives the edges).
- **Scopes** (both in every table): `all` = every gallery crop; `cross_track` = gallery crops whose hypothesis differs from the
  query's (the tracker's own continuation is removed: the re-link situation, where re-ID can help a tracker). The pairs of the
  same hypothesis are the `own_track` pairs; counts of both are reported.
- **Score** = cosine of the templates (L2 normalised); no query-set pooling.
- **Metrics**, each with its n (positives / negatives / scored queries), for: every lag (1..N), every d-bin, and every (lag, d-bin) cell:
  - pair AUC and TAR at FAR 1 % (TAR only with >= 100 negatives, else n/a). **Implemented from score histograms** (2000 bins on
    [-1, 1], resolution 0.001; one histogram per scope, class, lag and d-bin, exactly mergeable over videos and sets, memory
    independent of the number of pairs). A positive and a negative in the same bin count 1/2 (a tie), so the AUC differs from
    the exact `exact_auc` by at most about 0.0003 in the audit; TAR uses the bin edge (its FAR is at most 1 %). Top-1 is exact;
  - positive rate = positives / (positives + negatives) in the cell (shows how often a same-vehicle pair is at that d and lag);
  - query top-1 (a query is scored when the gallery has a candidate with its identity; top-1 = the best-scoring candidate has the
    query's identity), without gate and with the **distance gate**: candidates restricted to `d <= gate_m + gate_speed_mps * k / fps`
    (`fps` = `crop_params.effective_fps`, 30 if missing; unknown d = not gated). Defaults 3 m, 40 m/s (untuned, as the road gate
    of the events). **Miss rule**: a scored query is a miss with the gate when all candidates are removed or all its positives are
    removed; with only some positives removed it can still be a hit. `n` (scored queries) is the same with and without the gate;
    ties in the cosine go to the lowest hypothesis id. The report counts, per lag, the scored queries whose positives were **all**
    gated out and those with only **some** gated out. The gated top-1 is a diagnostic, **not the headline**: the headline is the
    ungated cross_track AUC / top-1 (the `full_eval` headline line gives them, with the gated top-1 in brackets). Top-1 is given
    per lag and overall, not per d-bin;
  - **speed diagnostic** per video: the median own-track speed in m/s (median over consecutive crops of one hypothesis with
    reliable positions of `d / frame gap * fps`), the fps used and where it came from (`crop_params.effective_fps` or the 30 default),
    and a warning line (also on stderr) when the median is above `--gate-speed-mps` (the gate is tighter than the vehicles
    move: check the video fps). In `metrics.json`: `videos[].median_speed_mps`, `speed_n`, `fps`, `fps_source`, `speed_warning`.
- **Outputs** in `--out`: `report.md` (definitions, the lag table at lags 1 2 5 10 20 30 45 60 for scopes all and cross_track, the
  d-bin table, the gate diagnostic, the speed / fps table, the totals per set, counts, skipped videos), `per_lag.csv`, `per_dbin.csv`, `per_cell.csv` (lag x d-bin),
  `per_set.csv` (overall numbers per split set and scope), `per_video.csv`, `metrics.json`, `config.yaml`, and unless `--no-plots`, in `plots/`: AUC vs lag and top-1 vs lag (curves for
  none / distance gate, both scopes; dotted lines on a log right axis give the n behind each point; a scope with no lag of >= 20
  positives and negatives is not drawn and the plot says so), positive rate vs d per lag group (n at each point; log axis for
  cross_track, zero rates not drawn and said so), a lag x d-bin heatmap of AUC (cells with fewer than 20
  positives or negatives masked and said so), score distributions (positive vs negative) per d-bin; the same per video in
  `plots/per_video/<video>.png`.
- Reading note: d is a physical constraint, so small d and small lag are easy and hard negatives are the other vehicles
  close by; a cell with few positives says nothing about re-ID. The headline for re-linking is `cross_track`.

### 4b.1 Problems-only mode (`--problems-only`, v0.6)

Matches at the swap / switch frames only, as a real-time re-linker would: the crops at T-k (k = 1..N) against the crops at T, for
the frames T of the problems.

- **T** = `frame` of every problem of `meta.json` with `frame` not null and type `swap` or `switch` (other types and problems
  without a frame are not used). Every other frame is skipped; `--t-step` is **ignored** (the report and `--help` say so; the
  config stores `t_step: null`). Videos with no such problem are skipped and listed in the report (`videos_no_problems`), as are
  videos without a template.
- **Blocks** (a block = the queries at T-k against the gallery at T; gallery = every crop at T).
  `involved`: one block per problem; two problems at one T are two blocks with their own queries, and a crop involved in two
  problems is counted once per problem, so **pooled positives / AUC / top-1 weight a T by the number of problems with involved
  queries there** (the report says so). `all`: the block does not depend on the problem, so **each distinct T is scored once per
  video**; a T shared by a swap and a switch counts for each of its types (swap and switch tables), `both` counts it once (swap +
  switch can exceed both); its `per_problem_lag.csv` rows carry the problem ids and types of the T joined by `;` (`p1;p5`,
  `swap;switch`), one row per query. In `problem_status` every problem of such a T reports the queries of the block.
- **Queries** (`--queries`, default `involved`): `involved` = the crops at T-k (k = 1..N) of the hypotheses in the problem's
  `hypo_ids` (the h2 of a switch that exists only from T on has no query of its own; a problem with no involved crop in
  T-N..T-1 has no query and is listed with its reason in "Problems without a query"); `all` = every crop at T-k, as in the
  all-frames mode.
- Scopes `all` and `cross_track` (own hypothesis removed), d-bins, distance gate, the speed check, the 2000-bin histograms: as in the
  all-frames mode. Levels are kept per problem type (`swap`, `switch`) and `both` (accumulated directly, see the blocks above).
- **Extra outputs** (same layout otherwise): `per_problem_lag.csv`, one row per query: video, set, problem_id, type, T, lag, query
  hypo_id, identity, query_crop_uid and, per scope: `n_gallery`, `has_positive`, `top1` (ungated; empty without a positive), `rank_best_pos`
  (1 = top-1, ties to the lowest hypothesis id), `d_best_pos` (m), `cos_best_pos`, `cos_best_neg`. `per_lag.csv`, `per_dbin.csv`,
  `per_cell.csv`, `per_set.csv`, `per_video.csv` get a `type` column (swap, switch, both) and `per_lag.csv` an `n_queries`
  column (also in the all-frames mode). `metrics.json` has `by_type` (per type: `total` and `sets`), `problem_status` (per problem:
  video, id, type, T, hypo_ids, n_queries, reason) and `videos_no_problems`.
- **report.md**: the section "Problems: lag table" at lags 1 2 5 10 20 30 45 60 per type (swap, switch, both) and scope with the
  number of problems, queries, scored queries, positives, negatives, AUC (marked `*` with fewer than 20 positives or negatives), top-1
  with its n, then the list of problems without a query; the other tables are the sums over both types.
- **Plots**: `auc_vs_lag.png` and `top1_vs_lag.png` have one panel per type (swap, switch, both; `cross_track` is the headline), x range
  1..max-lag in every panel, dotted = the n behind each point. The AUC curve leaves out lags with fewer than 20 positives or
  negatives; the top-1 curve leaves out lags with fewer than 5 scored queries (both in the all-frames mode too); the panel says so. The
  other plots and the per-video plot are as in the all-frames mode (sums over both types).
- `full_eval --temporal-problems-only [--temporal-queries involved|all]`: the temporal step writes to
  `<work>/temporal_problems/<model>__<preproc>/` (own skip marker: its `report.md`; a rerun with other options stops as in 4b) and
  prints, per type, the `cross_track` AUC and top-1 at lag 1 and at the last lag. The gate options are `--gate-road-m` /
  `--gate-road-speed-mps` there (`--gate-m` / `--gate-speed-mps` standalone).

### 4b.2 Lag sheets (`lag_sheets.py`, v0.7)

In `--problems-only` mode one sheet per swap / switch problem that has at least one involved query crop (queries mode `all` too:
the sheet shows the involved hypotheses only): `<out>/sheets/<video>/<problem_id>.jpg`, and `<out>/sheets/<video>/index.md` (one
row per problem: type, T, hypotheses, GT ids, number of involved query crops (each crop of the problem once, also when another
problem at the same T shares the hypothesis), gallery size, the best rank of the best positive over the involved queries at lags
1..max-lag for scopes `all` and `cross_track` (equal to the minimum of `rank_best_pos_<scope>` of the problem's rows in
`per_problem_lag.csv`; `-` = no positive), and links to the other parts). On by default; options `--no-sheets`, `--sheet-queries 6`
(>= 1; queries per involved hypothesis), `--max-sheets N` (>= 1; cap over all videos: `report.md` says how many were written and how
many dropped, and every video that lost sheets has a line in the report and a note in its `index.md`), `--videos-dir` / `--annotation-dir`
(context panel; both are needed, a warning says so when only one is given, and the sheet options without `--problems-only` print a
warning that they are ignored). `full_eval --temporal-problems-only` passes `videos_dir` / `annotation_dir` of the config, has
`--temporal-no-sheets`, `--temporal-sheet-queries`, `--temporal-max-sheets` (part of the rerun check: `sheets`, `sheet_queries`,
`max_sheets` in `config.yaml`) and prints the sheets folder in its Paths block.

Layout (a query x gallery matrix with images on both axes; what is shown is decided by `sheet_layout`, where it goes by
`sheet_geometry` (both pure; a test checks that no two texts overlap, at 5, 16, 17, 35 and 120 gallery crops) and only painted by `draw_sheet`):
- Header: video, problem id, type, T, hypotheses (prediction ids), problem GT ids, queries mode, model name (templates manifest),
  lags, a red note when the context panel is missing, and for several parts `part k/n, columns a-b of m` and the ordering rule.
- **Rows** = queries: one block per involved hypothesis h (title `h=<h> (prediction id)`; a hypothesis with no crop at lags
  1..max-lag, e.g. the h2 of a switch that appears at T, has a title and no rows). Up to `--sheet-queries` crops of h at frames
  T-max-lag..T-1, evenly spaced, always the earliest and the nearest to T (n = 1: the nearest), ordered by frame. Row header:
  the crop, `h=<hypo> GT=<crop identity or ->`, `lag k (frame f)`, rank of the best positive for `all` / `cross_track`, d (m) to
  the best positive per scope (`?` unknown, `-` no positive). Ranks and d come from the `per_problem_lag` row of that crop. The
  row is always tall enough for its text.
- **Columns** = the gallery: every crop at T, header tile with `h=<hypo>` and `GT=<id or ->` on two lines (involved hypotheses: orange
  frame and `INV`). **Up to 16 crops: one sheet, sorted by hypothesis id (then crop uid). More than 16: parts of at most 16 columns,
  `<problem_id>.jpg` = part 1 and `<problem_id>_p2.jpg`, `_p3.jpg`, ... with the same rows, header and legend; the columns are
  ordered involved hypotheses first (by hypothesis id), then by the highest cosine over the displayed rows (descending, ties by hypothesis id).**
  The `own` / `top1` / `a` marks, the ranks and the best-positive columns are computed over the whole gallery, not the part; the row
  text names the part (`top1 in cross p1, all p2`, `best pos in cross p3`) when the top-1 or the best positive of the row is in another part.
- **Cell** = cosine of the two templates (2 decimals, font scaled to the cell) on a diverging scale (blue at cos <= 0, white at 0.5,
  orange at cos >= 1); border green = positive (same non-null GT id), red = negative, grey = a GT id is missing; the query's own
  hypothesis column has a dotted inner border and `own`; the top-1 of the row under `cross_track` (own removed; ties: the first
  column in hypothesis order) has a thick border and `top1`, its number is bold red when it is a negative; the top-1 under `all` has
  a small `a`. A legend at the bottom explains this.
- **Tiles**: 112 px, shrinking with the columns of a part down to 80 px and never below (16 columns: 88 px).
- **Context panel** (when `--videos-dir` and `--annotation-dir` are given and the files exist): frame T decoded once per video in
  order (the n-th decoded frame is frame n, as in `track_dataset.py`; the capture is always released), downscaled to the sheet width
  (never up), with the **predicted boxes of the crops at T** (the gallery's boxes; boxes dropped as too small / cut by the edge have no
  crop and are not drawn) solid with `h<hypo>` (involved hypotheses orange and thick) and the annotation boxes of frame T dashed blue
  with `GT<id>` (labels are kept inside the panel; an annotation label goes above its box when it would leave the bottom edge). The
  same panel is on every part. A missing video or annotation file, or an undecodable frame, skips the panel; the sheet, `index.md`
  and `report.md` carry the note.
- `report.md` has a "Sheets" subsection (count, path, parts, cap, notes).

## 4c. Recovery (post-event re-link) evaluation (`recovery_eval.py`, v0.8)

Question: after a swap or switch, can re-ID **correct** the tracker? The crops of the 10 frames after the event are matched against
the history before it, represented equally by its start, middle and end, and the re-ID decision is compared with the tracker's own
assignment (the query's own hypothesis).

```
python -m problem_extractor.recovery_eval --dataset <out_dir>/track_set --templates <work>/templates/<model>__<preproc> --out <dir>
    [--post-frames 10] [--post-offset 0] [--history-window 60] [--parts 3] [--per-part 2] [--post-queries involved|all]
    [--gate-m 3] [--gate-speed-mps 40] [--videos-dir D --annotation-dir A] [--sheet-queries 6] [--no-sheets] [--max-sheets N]
```
`--out` must be new (an existing `report.md` is refused). Decisions (made by the lead, listed in the report):

- **Problems**: swap and switch problems with a frame T (as the temporal problems-only mode). Template loading, alignment check and
  `load_video` are those of `event_eval`.
- **Queries** (`--post-queries`, default `involved`): the crops of the involved hypotheses (`all` = every hypothesis) at frames
  `T+offset .. T+offset+post-1` that exist in the track set (default T..T+9; frame offset k = frame - T - offset, 0..post-1). Each
  crop is a query with its own per-crop GT id (`identity_id`); null GT = not scored. A query is counted once per problem
  (two problems sharing a hypothesis and a T count it twice; `all` also counts the same crop for two problems at one T twice).
  **Track-level query**: per involved hypothesis, the mean of the unit embeddings of its post crops and the majority GT of those crops
  (ties: smaller id); one row per (problem, hypothesis) in `per_problem.csv` (ungated, headline variant only).
- **Gallery** = history tracks: every hypothesis (all segments merged) with at least one crop in `[T-history_window, T-1]` (default 60;
  the involved hypotheses are included). Each track is represented by **sampled crops**: its window crops sorted by frame are split
  into `--parts` contiguous groups of (nearly) equal crop count (`numpy.array_split`; default 3 = start / mid / end) and `--per-part`
  crops (default 2) are taken evenly spaced from each group (one crop: the middle one). A track with fewer crops than
  `parts * per_part` uses all of them (same groups); with fewer crops than `parts` it has one part per crop. The number of sampled
  crops per part is recorded (`n_per_part`). Track identity = the most frequent per-crop GT among its sampled crops (ties: smaller id,
  numeric order) and **purity** = the share of the sampled crops with that GT (null counts in the denominator). A gallery track is
  **correct** for a query when its identity is not null and equals the query's GT.
- **Score** of a gallery track for a query = cosine of the query to the unit of the mean of the unit embeddings of the track's
  sampled crops (variant `mean`, **headline**) or the maximum cosine over its sampled crops (`max`); variants `start`, `mid`, `end` =
  the `mean` score using only the first / middle (`P // 2`) / last part (P = the track's number of parts; with one part all three
  are that part). Ranking: descending score, ties to the lowest hypothesis id.
- **Scored query**: GT not null and at least one correct gallery track exists (independent of variant and gate).
- **Distance gate** (diagnostic, as in 4b): a gallery track is a candidate only if the road position of its last window crop is
  within `gate_m + gate_speed_mps * (frame_q - frame_last)/fps` metres of the query's road position; unknown on either side = not
  gated; fps = `crop_params.effective_fps` else 30, with the median own-track speed check of 4b (warning when above the gate speed). A
  scored query with no correct candidate left is a miss (n unchanged). Every variant is computed with and without the gate.
- **Metrics** (each with n; per type swap / switch / both, per frame offset, per set, per video, per variant, gated / ungated): re-ID
  top-1, top-3, mean rank of the first correct track (over scored queries that have one).
- **Tracker baseline and correction analysis** (the main result). The tracker's assignment of a query is its own hypothesis:
  `own_correct` (the hypothesis is a gallery track and its identity equals the GT), `own_wrong` (a gallery track, other identity or
  none), `own_absent` (no crop in the history window: the tracker started a new track; e.g. the h2 of a switch). On scored queries:
  table own status x re-ID top-1 (correct / wrong); **tracker accuracy** = share `own_correct`; **re-ID top-1 accuracy**;
  **CORRECTED** = (own_wrong or own_absent) and re-ID top-1 correct; **HARMED** = own_correct and re-ID top-1 wrong; **net** =
  corrected - harmed; the share of tracker errors re-ID would fix (corrected / (own_wrong + own_absent)) and the share of correct
  assignments it would break (harmed / own_correct). It is the argmax decision **without a threshold**.
- **Threshold analysis** (headline variant, ungated, scored crop queries): re-ID overrides the tracker only if its top-1 track is not
  the own track, its score is >= t and the own track's score (-inf when absent) is strictly below it; otherwise the tracker's
  assignment stays. Sweep t = none, 0.0, 0.05, ..., 1.0: corrected / harmed / net (equal to the argmax table except for exact score ties).
- **Outputs** in `--out`: `report.md` (definitions, headline table, correction tables per type, per-offset tables, per-variant table
  start / mid / end / mean / max, threshold table, track-level table, per-video speed check, skipped problems with reasons, videos
  skipped), `per_query.csv` (video, set, problem_id, type, T, hypo, frame, offset, query GT, scored, own status, own rank / score,
  headline top-1 track hypo / identity / correct, rank of the first correct track, and per variant top-1 correct, rank, top-1 score
  and best correct score; gated: top-1 correct and rank), `per_problem.csv` (the track-level queries), `per_video.csv`, `per_set.csv`,
  `threshold.csv`, `metrics.json`, `config.yaml`, `plots/` (stacked bars corrected / harmed / unchanged per type, top-1 and tracker accuracy vs frame
  offset, top-1 by variant, net vs threshold, per-video summary) and `sheets/`.
- **Sheets** (`recovery_sheets.py`, same look and rules as 4b.2: `<out>/sheets/<video>/<problem_id>.jpg`, `_p2.jpg` ... above 16
  columns, `index.md` per video, tiles >= 80 px, geometry from real text sizes with a no-overlap test, `--sheet-queries 6`,
  `--no-sheets`, `--max-sheets N`, context panel from `--videos-dir` / `--annotation-dir`). Panel = frame `T+offset` with the predicted
  boxes of its crops (`h<id>`) and the annotation boxes (`GT<id>`). **Rows** = up to 6 post-event crops per involved hypothesis, evenly
  spread over the post frames (always the first and last), labelled `h=<hypo> GT=<gt>` / `frame f (offset +k)`, with the tracker status
  (`own correct | own wrong | own absent`), re-ID top-1 (`correct | wrong`), the verdict (`CORRECTED | HARMED | same`) and the rank of
  the first correct track (a query that is not scored says why). **Columns** = the gallery tracks: header = a vertical strip with one
  thumbnail per part (the first sampled crop; letters s m e), `h=<hypo>`, `GT=<identity> (purity %)`, `INV` for involved
  hypotheses. **Cell** = the headline score and the per-part scores `s m e` in small text; border green = correct track, red = wrong,
  grey = a GT is missing; `own` (dotted inner border) on the row's own hypothesis; `top1` (thick border) on the best column, its number
  bold red when it is wrong. Over 16 columns: parts of 16, involved tracks first, then by the highest headline score over the rows;
  marks and ranks are over the whole gallery and the row text says in which part the top-1 / the first correct track is.
- `full_eval` step `recovery` (after `temporal`, output `<work>/recovery/<model>__<preproc>/`, skip marker `report.md`; options
  `--recovery-post-frames`, `--recovery-history-window`, `--recovery-parts`, `--recovery-per-part`, `--recovery-queries`,
  `--recovery-no-sheets`, `--recovery-max-sheets`; the gate from `--gate-road-m` / `--gate-road-speed-mps`; `videos_dir` /
  `annotation_dir` from the config; a rerun with other options stops as for the other steps). It prints the headline: tracker
  accuracy, re-ID top-1, corrected, harmed, net and n for `both`.

## 5. Tests and checks

- Unit tests for every rule above on tiny synthetic `meta.json` + template npz files (no video, no GPU): segment splitting,
  event roles, kalman field, query / gallery / pair labels, each gate, bins, skipped reasons, the cache/alignment refusal, the sheet
  is written and is a readable JPEG.
- Integration test (script or unittest, outside the repo for data): two videos (`787` and a renamed copy `788`: tracking, eval
  files, annotation, calibration, synthetic 1920x1080 video whose boxes are filled with a colour per **GT annotation id**) and a
  4x4x4 colour histogram stand-in encoder: `full_eval` runs every step; the kit evaluation and `event_eval` finish; the result on
  this synthetic data must be a high pair AUC (a pipeline check only, not a re-ID result).
- Existing tests must still pass: `.venv/bin/python -m unittest discover -s problem_extractor/tests -t .` and the kit selftest
  (`cd reid_eval_kit && ../.venv/bin/python selftest.py`).
- Docs: this file stays the contract (update it when something changes); `docs/PROBLEM_REID_V2.md` is not edited except to link here;
  `.claude/skills/run-problem-reid/SKILL.md` gets the new command and the `--device cuda` fix (`reid_problem` accepts `cpu|cuda`).

## 6. Decisions made without the user (listed in the final report)

- Mixed hypotheses are split by label run for the kit view (section 3.1); the problem-event view regroups by `hypo_id`.
- Unlabelled tracks (identity null) keep the kit default: the tracklet id is their identity, so they only form negatives.
- Gate defaults: 100 px (motion, as before), 3 m + 40 m/s (road) - starting values, to tune on real data.
- Every eligible video is in validation or test; `val_frac` 0.2.
- No site information exists in the track set, so site-disjoint validation is not possible (kit warning kept).
