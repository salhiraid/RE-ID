# Problem extractor — spec and formats

**Status:** v0.3, implemented in `problem_extractor/`. Open points are in section 7.
**Code:** `problem_extractor/` (`python -m problem_extractor --config configs/problem_extractor.yaml [--dry_run]`).
**Tests:** `.venv/bin/python -m unittest discover -s problem_extractor/tests -t .`

## 1. Inputs (all paths in the YAML config)

**Video ids.** The set of videos is the set of tracking prediction files: the id of each prediction file is its file stem. Prediction files are `<tracking folder>/<video_id>.txt` (flat) or `<tracking folder>/<folder>/<video_id>.txt`. No CSV is needed.

| key | meaning |
|---|---|
| `csv` | optional, null by default. A CSV with an `id` column (UTF-8, a BOM is accepted; other columns are ignored). It is only a filter on the ids: used when `video_ids` is null. If it has no `id` column the run stops with the columns it found |
| `eval_all` | folder with the per-video eval files of this run. If `<eval_all>/all/` exists it is used, else `eval_all` itself. Required |
| `tracking_dir` | optional. Tracking folder used directly. Predictions: `<tracking_dir>/<video_id>.txt` (flat) or `<tracking_dir>/<folder>/<video_id>.txt`. If set (not null), it wins over `algo_root` |
| `algo_root` | used when `tracking_dir` is not set: tracking files are read from `<algo_root>/tracking_all/<folder>/<video_id>.txt` (same discovery rules as `tracking_dir`). One of `tracking_dir` / `algo_root` is required |
| `videos_dir` | folder with the video files, found by id: `<videos_dir>/<video_id>.<ext>`, ext matched case-insensitively among `mp4`, `avi`, `mov`; if not at the top level, one subfolder down. null = no crops are written. A video that is not found is listed in `videos_missing` (the run goes on) |
| `frame_base` | 0 (default, in the config) or 1. With 1, every eval frame and every tracking frame is shifted by -1 before lookup. Open point, see section 7 |
| `out_dir` | output root; must not be inside a git repository |
| `window_frames` | half-width W of the crop window around an event (default 30) |
| `crop_size` | 224 (the kit loader checks 224x224) |
| `min_box_px` | 32; crops with width or height below this are skipped (reason `too_small`) |
| `video_ids` | optional explicit list of ids (a filter). When set, `csv` is not used for selection. null = every predicted id (or every predicted id in `csv`) |
| `overwrite` | false: refuse to overwrite an existing `problem_set/videos/<id>/meta.json` |

**Selection rules.**
- Processed ids = predicted ids (after the `video_ids` / `csv` filter).
- An id with predictions and no eval file at all: `problems.json` is written with zero problems, and the run logs it (`ids_without_eval`). Eval files missing for some kinds are logged per kind, as before.
- An id with eval files but no predictions: skipped (`ids_eval_without_prediction`).
- An id with prediction files in two places (flat and subfolder, or two subfolders): an error for that id, logged once; the id is not processed (`ids_duplicate_prediction`, and its entry in `videos` has the error).
- Gaps are not logged per id. Each gap (`ids_eval_without_prediction`, `ids_without_eval`) gives one summary line at the end of the run with the count and the first 10 ids; the full lists are in `summary.json`. Per-id messages remain for real errors (unreadable file, bad line count, duplicate prediction, eval parse error).
- An id listed in `video_ids` with no predictions: logged as a warning.

**Tracking file.** `<tracking folder>/<video_id>.txt` or `<tracking folder>/<folder>/<video_id>.txt`, whitespace separated, one prediction per line:

```
frame id x y w h score category quality assoc [31 x: visibility x y] vx vy svx svy
```

- Columns 0-5 are `frame`, `id`, `x`, `y`, `w`, `h`. Column 6 is `score` (must be a number). Column 7 is `category`, kept as text.
- Everything after column 7 is ignored, whatever it contains and however many tokens it has (for example `[31`, `x:`, `visibility`).
- A line with fewer than 8 columns, or a non-numeric score, is a bad line (counted, skipped).
- `x, y` is assumed to be the **top-left corner** (MOT convention). Not confirmed on real data (section 4).
- Lines starting with `#` are comments. The video id is the file stem (`<video_id>.txt`). Two files for one id is an error for that id (not processed).
- **Timing files are not predictions.** A `.txt` whose stem contains a dot (e.g. `549.time.txt`) is ignored silently and counted in `timing_files_ignored`. The count includes any other dotted stem.

**Eval files.** `<eval folder>/<video_id>.<kind>.txt` or `<eval folder>/<video_id>_vehicle.<kind>.txt` (the `_vehicle` form wins if both exist). Kinds read by the parsers:

| kind | format | parsed as |
|---|---|---|
| `list_associations` | `({H}, {G})` per line, H and G comma-separated integer sets | hypo->GT and GT->hypo maps |
| `significant_switchs` | `K: h1-->h2` per line, K = frame | switch events |
| `swaps` | quoted blocks `"name" frame hypo`; lines starting with `%` are comments; or a Python dict literal; or free lines `frame id [id ...]` | swap events (frame, hypo) |
| `track` | summary lines (regexes below) | missed GT ids and false hypo ids |

Track summary regexes (as specified): `Recall Missed GT ids (due to coverage)\s*:(.*)$`, `Recall Missed GT ids (due to late init)\s*:(.*)$`, `Recall Missed GT ids (due to Switch/Swap)\s*:(.*)$`, `Number of missed GT ids (due to Switch/Swap)\s*:(\d+)`, and `(?:Precision problematic Hypothesis ids|Precision False hypo ids)\s*:(.*)$`. Lists are `;`-separated integers. The count line is only cross-checked against the list length (a warning is logged on mismatch).

Eval file kinds present in the folder that are not read (anything other than the four kinds above, e.g. `significant_swaps`, `misses`) are not parsed. They are counted over the whole eval folder in `eval_kinds_unused` in `summary.json`, and they do not make an id an eval id.

**Swap entries come in pairs.** The swaps file lists two entries (frame, hypo) per swap event: the last frame where the hypothesis still carries the old GT label (a) and the first frame where it carries the new one (b) (verified on video 787: 18 entries = 9 events, the label changes exactly between a and b). `build_problems` groups the entries per hypothesis, sorts them and pairs them consecutively: one `swap` problem per pair, `frame` = b (the event frame used everywhere downstream: crops, history before it, post-event window from it), `last_old_frame` = a (the crop window of the history reaches back to a when `window_frames` is smaller). An entry a pairs with the next entry b only when the hypothesis has no tracked frame strictly between them (b is the next frame of the hypothesis after a); otherwise a is a lone entry and the pairing goes on from the next entry, so one missing entry shifts no later pair (h173: 705, 713, 714 gives lone 705 and the pair (713, 714)). A lone entry on the tracked frame right after the previous pair's b is the b of a one-frame label (the parser deduplicates the repeated frame) and pairs with that b. A lone entry stays an event with `frame` = that entry, `last_old_frame: null`, a `note` ("lone swap entry (it may be the last old frame or the new-label frame; event frame may be 1 early)"), a warning in `summary.json` (`videos.<id>.warnings`) and the count `swap_problems_unpaired`. A paired swap whose last old frame is before frame 0 (`frame_base`) keeps its event with `last_old_frame: null`, a note, a warning and the separate count `swap_last_old_before_0`. The label check of the track set (docs/FULL_EVAL.md section 3.2.1) confirms or refutes the event frame from the crop labels. A switch is different: T = the first frame of h2 (unchanged, `docs/PROBLEM_REID_V2.md` section 6 item 0).

Eval frames (switch K, swap frame) are shifted by `-frame_base`; an event that becomes negative is dropped with a warning.

A missing file for a video is treated as empty and logged. A parse error in one eval file marks that video as failed in `summary.json` and the other videos continue.

## 2. Problem list per video

Output: `<out_dir>/problems/<video_id>/problems.json`, a JSON list of records:

```
{"problem_id": "<video_id>_<type>_<n>", "type": "swap|switch|miss_cov|miss_init|miss_ss|precision",
 "frame": <int or null>, "hypo_ids": [<int>...], "gt_ids": [<int>...],
 "boxes": [{"hypo_id": h, "frame": f, "box": [x, y, w, h]}, ...],
 "problems_version": 2, "last_old_frame": <int or null>   (swap only)}
```
`problems_version` 2 (every record): a swap is one problem per (last old frame, first new frame) pair of the swaps file (below); version 1 had one swap problem per swaps-file entry. Downstream steps refuse an older `problems.json` (docs/FULL_EVAL.md section 3.3).

`n` counts from 1 within each type, ordered by (frame, hypo ids, gt ids). Output is deterministic.

| type | source | frame | hypo_ids | gt_ids | boxes |
|---|---|---|---|---|---|
| `swap` | `swaps`, one record per consecutive pair of entries of a hypo (see below), deduplicated | event frame b = the first frame with the new label (0-based); `last_old_frame` = a | `[hypo]` | GT of the hypo (association map; may be empty or several) | predicted box of the hypo at b, and at a (`which: last_old`), each omitted if absent |
| `switch` | `significant_switchs`, one record per (K, gt, h1, h2), deduplicated | K (0-based) | `[h1, h2]` | GT inferred by the rule below (`[]` = unknown; several = ambiguous) | boxes of h1 and h2 at K |
| `miss_cov`, `miss_init`, `miss_ss` | track summary, one record per missed GT id | null | hypos associated with that GT (may be empty) | `[g]` | first and last frame of each hypo (`which`: `first` / `last`) |
| `precision` | track summary (both wordings, union), one record per hypo id | null | `[hypo]` | GT of the hypo (may be empty) | first and last frame of the hypo |

**Switch GT rule** (`problems.gt_of_switch`): the GT ids common to h1 and h2 in the association maps; if none, the unique GT of h1 if it has exactly one; else the unique GT of h2 if it has exactly one; else `[]` (unknown). If several GT ids are common, all are listed in `gt_ids` (see section 3, label rule).

**Boxes** are read from the tracking file, `[x, y, w, h]`. A hypo id that is not in the tracking file gives no box entry.

**Miss and precision problems** are written to `problems.json` and `problem_summary.csv` like the others, but **no crops are exported for them** (no event frame). This is unchanged from v0.1 and is an open point: the data owner has not yet decided whether they need crops (section 7, item 4).

Summaries:
- `<out_dir>/problems/problem_summary.csv`: `video_id, problem_id, type, frame, last_old_frame, hypo_ids, gt_ids` (one row per problem; id lists joined with `;`).
- `<out_dir>/problems/summary.json`: `problems_version`, `swap_problems_unpaired`, `swap_last_old_before_0`, `by_type` totals, per-video counts, per-video `label_source_counts` (when crops were written), missing eval files, parse errors, warnings, bad line counts. Id lists: `ids_with_predictions`, `ids_with_eval`, `ids_processed`, `ids_duplicate_prediction`, `ids_eval_without_prediction`, `ids_without_eval`; `videos_missing` (ids whose video was not found under `videos_dir`); per video `crops_skipped` when no crops were written (`videos_dir not set` or `video not found`). Discovery: `tracking_dir` (the folder used), `tracking_layout` (`flat`, `subfolder` prediction file counts), `timing_files_ignored`, `eval_kinds_unused` (eval file count per kind not read by the parsers, e.g. `{"significant_swaps": 1000, "misses": ...}`).

## 3. Problem crop dataset

Output: `<out_dir>/problem_set/videos/<video_id>/meta.json` and `crops/<problem_id>/<hypo_id>/<frame>.jpg`. Readable by `reid_eval_kit/reid_data` (`load_dataset(<out_dir>/problem_set)`).

**Which problems get crops:** swap and switch only. Each event gives frames `[T-W, T+W]` (a swap: from `last_old_frame` when that is earlier) for every involved hypo id, where W = `window_frames`, using the predicted box from the tracking file. Frames before 0 are skipped.

**Video lookup.** The frames come from `videos_dir`, found by video id (section 1). If `videos_dir` is null, no crops are written and a message is logged (problems.json is still written). If the video of an id is not found, that id gets problems.json and no crops, and it is listed in `videos_missing`; the run does not fail.

**Copies per problem.** Each problem keeps its own copy of every crop. A box requested by two problems (for example a swap and a switch at the same frame) is written twice, to `crops/<problem_id_1>/<hypo>/<frame>.jpg` and `crops/<problem_id_2>/<hypo>/<frame>.jpg`. Each copy is its own track in `meta.json`:
- `track_id` = `tracklet_id` = `<problem_id>_<hypo_id>`;
- `problem_id`, `hypo_id` are also stored in the track;
- `tracks[*].crops[*].crop_file` references the copy path.

**Crop rules:**
- Accepted: box fully inside the image (checked with `dataset_generator.geometry.is_cut_by_edge`, which also treats a box touching the edge as cut), and `min(w, h) >= min_box_px`.
- Rejected, recorded in `rejected_crops` with reason: `cut_by_edge`, `too_small`, `frame_not_in_video`. Each rejected box is listed once, with the `problem_ids` that asked for it. Too-small crops are also logged.
- Letterboxing: `dataset_generator.geometry.letterbox_crop` (scale = 224 / max(w, h), centred, black padding), BGR JPEG quality 95. `crop_transform` = `{pad_x, pad_y}`.
- Each crop record: `frame`, `crop_file`, `identity_id`, `label_source`, `frame_offset_to_event` (frame minus the problem's event frame), `role` (`event` if the frame equals the event frame, else `window`), `bbox`, `crop_transform`, `timestamp_s`. The problem is identified by the track and by the path.

**Identity label (per problem, applied to every crop of that problem, both hypotheses):**

| problem | identity_id | label_source |
|---|---|---|
| switch with exactly one GT id in `gt_ids` | that GT id (string) | `switch_gt` |
| switch with several common GT ids | null | `ambiguous` (the problem record lists all ids; the label is not chosen) |
| switch with no GT id (`gt_ids` = `[]`) | null | `unknown` |
| swap whose hypo has exactly one GT id | that GT id (string) | `swap_gt` |
| swap whose hypo has several or no GT ids | null | `unknown` |

Switch crops do not use the per-hypo association. Every null label is listed in `identity_notes` with the reason.

**meta.json:** `video_id`, `n_crops` (= number of crops listed under `tracks`), `n_tracks`, `tracks` (each: `track_id`, `tracklet_id`, `problem_id`, `hypo_id`, `identity_id`, `label_source`, `crops`), `label_source_counts`, `rejected_crops`, `identity_notes`, `crop_params` (size, window_frames, min_box_px, effective_fps, image_size), `source` (tracking file, video file, eval file names, `mode: "predictions"`).

The kit loader reads the track-level `identity_id`; a null identity falls back to `tracklet_id` and is reported by the loader.

**Dry run** (`--dry_run`): writes `problems/` only, no crops, no meta.json.

## 4. Assumptions made (to confirm on real data)

1. **x, y is the top-left corner** of the box (MOT convention). Not confirmed. If the tracker writes the centre, every box and crop is wrong.
2. **Frame base 0** (`frame_base: 0`): eval and tracking frames are 0-based indices into the video. Not answered (section 7, item 1). `frame_base: 1` shifts both by -1.
3. **Switch label rule**: the switch's `gt_ids` (common GT; if none, the unique GT of h1, else of h2) decides the crop label. The fallback to h1 or h2 gives a label even when the two hypotheses share no GT. If the label should use only the common GT, the fallback cases must become `unknown`.
4. **"The" GT of a swap** is the association set of its hypothesis: label only when that set has exactly one GT id. Several or none gives `unknown`.
5. **Tracking prediction line**: score is column 6 and category is column 7; both are required (a line with fewer than 8 columns is bad). The tracker's `quality`, `assoc`, `[31 ...]` and velocity columns are not used.
6. **`tracking_dir`** (and `algo_root/tracking_all`) accepts both layouts: flat `<video_id>.txt` and one subfolder level `<folder>/<video_id>.txt`. Files with a dot in the stem (`<id>.time.txt`) are not predictions.
7. **`eval_all`**: `<eval_all>/all/` is used if it exists, else `eval_all` itself.
8. Free-line swap format `frame id [id ...]`: the first integer is the frame, every further integer is a hypo id (one swap record each).
9. Dict-literal swap format: values are lists of `(frame, hypo)` pairs. Other shapes are a parse error for that video.
10. `miss_*` and `precision` problems are one record per GT id (miss) or per hypo id (precision).
11. Track summary count regex `Number of missed GT ids (due to Switch/Swap)\s*:(\d+)` is used exactly as written, so `: 1` with a space does not match (only `:1` with no space). It is cross-checked only.
12. **Video id = tracking prediction file stem** (`<video_id>.txt`), and the video file is `<videos_dir>/<video_id>.<ext>` (ext mp4, avi or mov, any case; or one subfolder down). Not confirmed on real data: the ids of the predictions must match the video file names.

## 5. Tests

`problem_extractor/tests/`:
- parsers: associations, switches, swaps in all three forms, track summary, prediction lines (exact line shape, variable extra tokens, category as text, bad lines, frame base), file discovery (id = file stem, eval ids from file names, video lookup by id with upper-case extension and one subfolder), CSV (BOM accepted, no `Video_file` needed, no `id` is an error);
- problems: swap at frame 10, switch GT rule, counts, first/last boxes, frame base, identity label rules (single, several, none);
- crops on a synthetic mp4: counts, one copy per problem (files and tracks), rejections, labels and `label_source_counts`, roles, pixel check of the event frame, several-GT switch (ambiguous), no-GT swap (unknown), no crops for miss/precision, load with the kit loader;
- tracking layouts: flat folder discovered, `.time.txt` ignored and counted, same id in both layouts is an error for that id (logged once), one summary line per gap with the full list in summary.json, unread eval kinds reported in `eval_kinds_unused`;
- pipeline: dry run, missing files, `tracking_dir` wins over `algo_root`, `eval_all` pointing at `all/`, ids from predictions only (csv as filter, eval-only ids skipped), prediction without eval gives an empty problems.json, video found by id in a subfolder, missing video listed and run continues, `videos_dir` null gives no crops, config checks (csv optional), refusal inside the repo, overwrite guard, CLI.

## 6. Not done

- Crops for miss and precision problems (no event frame; open point, section 7 item 4).
- Viewpoint, 3D position, occlusion, keypoints, score and attribute fields in crop records (score and category are parsed but not exported; the kit treats occlusion and position as unknown).

## 7. Open points

Decided in v0.2 (from the user's answers): eval folder per run (`eval_all`), tracking via `tracking_dir` or `algo_root`, prediction format and parsing, one crop copy per problem with the `crops/<problem_id>/<hypo_id>/` layout, identity labels per problem with `label_source`, ambiguous switch handling.

Still open:
1. **Frame base**: are eval and tracking frame numbers 0-based (current default, `frame_base: 0`) or 1-based (MOT convention)? Not answered. The config switch allows a change without code edits. A 1-based file with `frame_base: 0` shifts every crop by one frame.
2. **Who runs the eval tool**: us, or the data owner? This decides whether `eval_all/` is produced here or delivered.
3. **Window and miss/precision crops**: is `window_frames` = 30 right? Miss and precision problems still get no crops. Should they use the first and last frame of the hypo? Not answered.
4. The `Number of missed GT ids (due to Switch/Swap)` regex does not accept a space before the number. Should it?
5. The old visualizer script is not in the repository. Send it, or confirm that the regexes in the spec are the reference.
6. Real `swaps` files of the free-line and dict-literal forms have not been checked (section 4, items 8-9).
7. **Swap source**: the folder has eval files of kind `significant_swaps` (not read by the parsers yet; see `eval_kinds_unused`). Should they replace `swaps` as the swap source, or complement it (both read, one swap record per (frame, hypo) after dedupe)? Not decided; no parser change in this version.
