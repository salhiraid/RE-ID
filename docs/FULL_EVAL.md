# Full-dataset evaluation with the eval kit, plus swap/switch event evaluation

**Status:** v0.5 contract. Scope: `problem_extractor/track_dataset.py` (events in the metadata),
`problem_extractor/event_eval.py` (event evaluation from templates), `problem_extractor/temporal_eval.py` (lag evaluation, section 4b),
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
    [--max-lag 60] [--t-step 1] [--d-bins 1 2 5 10 20]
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
| `temporal` | `temporal_eval` (section 4b); its distance gate uses `--gate-road-m` / `--gate-road-speed-mps`; `--max-lag`, `--t-step`, `--d-bins` are passed through | `<work>/temporal/<model>__<preproc>/` |

`--steps` selects a subset (default: all). A finished `events` or `temporal` folder is skipped only when its `config.yaml` has the same options (gates; `max_lag`, `t_step`, `d_bin_edges`, gate); otherwise the step stops with an (old, new) message (use a new `--work` or the standalone script). The config is the existing `configs/problem_extractor.yaml` plus the keys of section 3.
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

## 4b. Temporal (lag) evaluation (`temporal_eval.py`, v0.4)

The kit's per-video evaluation pools every crop of a video. This one asks the tracking question: *can the crop of a track at
frame T-k be matched to the crops at frame T?*, for every frame T and every lag k = 1..N (N = 60), using the templates of
**all** crops (validation and test videos, reported per set and in total).

```
python -m problem_extractor.temporal_eval --dataset <out_dir>/track_set --templates <work>/templates/<model>__<preproc> --out <dir>
    [--max-lag 60] [--t-step 1] [--d-bins 1 2 5 10 20] [--gate-m 3] [--gate-speed-mps 40] [--no-plots]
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
