# Problem extractor — spec and formats

**Status:** v0.1, implemented in `problem_extractor/`. Open questions in section 7 are not decided.
**Code:** `problem_extractor/` (`python -m problem_extractor --config configs/problem_extractor.yaml [--dry_run]`).
**Tests:** `.venv/bin/python -m unittest discover -s problem_extractor/tests -t .`

## 1. Inputs (all paths in the YAML config)

| key | meaning |
|---|---|
| `csv` | CSV with columns `id` (video id) and `Video_file` (mp4 path; relative paths are resolved from the CSV folder) |
| `algo_root` | folder with `tracking_all/<folder>/<video_id>.txt` and `eval_all/all/` |
| `out_dir` | output root; must not be inside a git repository |
| `window_frames` | half-width W of the crop window around an event (default 30) |
| `crop_size` | 224 (the kit loader checks 224x224) |
| `min_box_px` | 32; crops with width or height below this are skipped (reason `too_small`) |
| `video_ids` | optional list; null = all CSV rows |
| `overwrite` | false: refuse to overwrite an existing `problem_set/videos/<id>/meta.json` |

**Tracking file.** `tracking_all/<folder>/<video_id>.txt`, MOT-style: `frame track_id x y w h [conf ...]`, whitespace separated, extra columns ignored, lines starting with `#` are comments. The video id is the longest numeric token of the file stem. Two files for one id is an error for that video.

**Eval files.** `eval_all/all/<video_id>.<kind>.txt` or `eval_all/all/<video_id>_vehicle.<kind>.txt` (the `_vehicle` form wins if both exist). Kinds:

| kind | format | parsed as |
|---|---|---|
| `list_associations` | `({H}, {G})` per line, H and G comma-separated integer sets | hypo->GT and GT->hypo maps |
| `significant_switchs` | `K: h1-->h2` per line, K = frame | switch events |
| `swaps` | quoted blocks `"name" frame hypo`; lines starting with `%` are comments; or a Python dict literal; or free lines `frame id [id ...]` | swap events (frame, hypo) |
| `track` | summary lines (regexes below) | missed GT ids and false hypo ids |

Track summary regexes (as specified): `Recall Missed GT ids (due to coverage)\s*:(.*)$`, `Recall Missed GT ids (due to late init)\s*:(.*)$`, `Recall Missed GT ids (due to Switch/Swap)\s*:(.*)$`, `Number of missed GT ids (due to Switch/Swap)\s*:(\d+)`, and `(?:Precision problematic Hypothesis ids|Precision False hypo ids)\s*:(.*)$`. Lists are `;`-separated integers. The count line is only cross-checked against the list length (a warning is logged on mismatch).

A missing file for a video is treated as empty and logged. A parse error in one eval file marks that video as failed in `summary.json` and the other videos continue.

## 2. Problem list per video

Output: `<out_dir>/problems/<video_id>/problems.json`, a JSON list of records:

```
{"problem_id": "<video_id>_<type>_<n>", "type": "swap|switch|miss_cov|miss_init|miss_ss|precision",
 "frame": <int or null>, "hypo_ids": [<int>...], "gt_ids": [<int>...],
 "boxes": [{"hypo_id": h, "frame": f, "box": [x, y, w, h]}, ...]}
```

`n` counts from 1 within each type, ordered by (frame, hypo ids, gt ids). Output is deterministic.

| type | source | frame | hypo_ids | gt_ids | boxes |
|---|---|---|---|---|---|
| `swap` | `swaps`, one record per (frame, hypo), deduplicated | event frame | `[hypo]` | GT of the hypo (association map; may be empty) | predicted box of the hypo at the event frame (omitted if absent) |
| `switch` | `significant_switchs`, one record per (K, gt, h1, h2), deduplicated | K | `[h1, h2]` | GT inferred by the rule below (`[]` = unknown) | boxes of h1 and h2 at K |
| `miss_cov`, `miss_init`, `miss_ss` | track summary, one record per missed GT id | null | hypos associated with that GT (may be empty) | `[g]` | first and last frame of each hypo (`which`: `first` / `last`) |
| `precision` | track summary (both wordings, union), one record per hypo id | null | `[hypo]` | GT of the hypo (may be empty) | first and last frame of the hypo |

**Switch GT rule** (`problems.gt_of_switch`): the GT ids common to h1 and h2 in the association maps; if none, the unique GT of h1 if it has exactly one; else the unique GT of h2 if it has exactly one; else `[]` (unknown). If several GT ids are common, all are listed (see section 7).

**Boxes** are read from the tracking file, `[x, y, w, h]`. A hypo id that is not in the tracking file gives no box entry.

Summaries:
- `<out_dir>/problems/problem_summary.csv`: `video_id, problem_id, type, frame, hypo_ids, gt_ids` (one row per problem; id lists joined with `;`).
- `<out_dir>/problems/summary.json`: `by_type` totals, per-video counts, missing eval files, parse errors, warnings, bad line counts.

## 3. Problem crop dataset

Output: `<out_dir>/problem_set/videos/<video_id>/meta.json` and `crops/<hypo_id>/<frame>.jpg`. Readable by `reid_eval_kit/reid_data` (`load_dataset(<out_dir>/problem_set)`).

**Which problems get crops:** swap and switch only. Each event gives frames `[K-W, K+W]` for every involved hypo id, where W = `window_frames`, using the predicted box from the tracking file. Frames before 0 are skipped. Miss and precision problems have no event frame and produce no crops (open question 4).

**Crop rules:**
- Accepted: box fully inside the image (checked with `dataset_generator.geometry.is_cut_by_edge`, which also treats a box touching the edge as cut), and `min(w, h) >= min_box_px`.
- Rejected, recorded in `rejected_crops` with reason: `cut_by_edge`, `too_small`, `frame_not_in_video`. Too-small crops are also logged.
- Letterboxing: `dataset_generator.geometry.letterbox_crop` (scale = 224 / max(w, h), centred, black padding), BGR JPEG quality 95. `crop_transform` = `{pad_x, pad_y}`.
- A crop requested by several problems is written once and lists all of them in `problem_ids`.
- `frame_offset_to_event` = frame minus the nearest event frame of the crop's problems. `role` = `event` if the frame equals one of those event frames, else `window`.
- Frame numbers are used as 0-based video frame indices (open question 1).

**meta.json:** `video_id`, `n_crops` (= number of crops listed under `tracks`), `n_tracks`, `tracks` (each: `track_id` = hypo id as string, `tracklet_id` = `<video_id>_<hypo id>`, `identity_id` = the GT id as string, `crops`), `rejected_crops`, `identity_notes`, `crop_params` (size, window_frames, min_box_px, effective_fps, image_size), `source` (tracking file, video file, eval file names, `mode: "predictions"`).

**Identity:** `identity_id` is the GT id from the association map of the hypo itself. If the hypo has no GT id or several, `identity_id` is `null` and the reason is listed in `identity_notes`. The kit loader then uses `tracklet_id` as the identity and reports it.

**Dry run** (`--dry_run`): writes `problems/` only, no crops, no meta.json.

## 4. Assumptions made (to confirm)

1. Frame numbers in the eval and tracking files are 0-based indices into the video.
2. Free-line swap format `frame id [id ...]`: the first integer is the frame, every further integer is a hypo id (one swap record each).
3. Dict-literal swap format: values are lists of `(frame, hypo)` pairs. Other shapes are a parse error for that video.
4. `miss_*` and `precision` problems are one record per GT id (miss) or per hypo id (precision).
5. Track summary count regex `Number of missed GT ids (due to Switch/Swap)\s*:(\d+)` is used exactly as written, so `: 1` with a space does not match (only `:1` with no space). It is cross-checked only.
6. Tracking folder: only `tracking_all/<folder>/<id>.txt` is searched (one level down). Eval folder: only `eval_all/all/`.
7. The old visualizer script was not available in the repository; its parsers are ported from the regexes and formats in the spec.

## 5. Tests

`problem_extractor/tests/`: parsers (associations, switches, swaps in all three forms, track summary, MOT tracking, file discovery, CSV paths), problem building (swap at frame 10, switch GT rule, counts, first/last boxes), crop export on a synthetic mp4 (counts, rejections, identity, shared crops, pixel check of the event frame, load with the kit loader), pipeline (dry run, missing files, refusal inside the repo, overwrite guard, CLI).

## 6. Not done

- Crops for miss and precision problems (no event frame; see open question 4).
- Viewpoint, 3D position, occlusion, keypoints and attribute fields in crop records (not in the spec; the kit treats them as unknown).

## 7. Open questions

1. Frame base: are eval and tracking frame numbers 0-based (used here) or 1-based (MOT convention)? A 1-based file would shift every crop by one frame.
2. Who runs the eval tool: us, or the data owner? This decides whether `eval_all/` is produced here or delivered.
3. Which tracker prediction format is used: MOT txt as specified, or another export? Confirm the column order and the meaning of `conf`.
4. Window and miss/precision crops: is `window_frames` = 30 right? For miss and precision problems there is no event frame, so no crops are made. Should they use the first and last frame of the hypo, or should the problem dataset cover only swaps and switches?
5. A crop used by two problems is stored once with both `problem_ids`. Is that acceptable for the dataset, or should each problem have its own copy?
6. Switch with several common GT ids: all are listed in `gt_ids`, and the crop identity is still per hypo. Is that the intended label?
7. For switches, the spec says the crop label is "the GT id" of the event, while `identity_id` is per hypo (from the association map). These agree when each hypo has one GT id. Which one should win when they differ?
8. The free-line swap format and the dict-literal swap shape are assumptions (section 4). Please send one real `swaps` file of each form, if they exist.
9. The `Number of missed GT ids (due to Switch/Swap)` regex does not accept a space before the number. Should it?
10. The old visualizer script is not in the repository. Send it, or confirm that the regexes in the spec are the reference.
