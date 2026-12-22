# Problem re-ID dataset v2: real tracking format, crop windows, keypoints, eval

**Status:** v0.4 contract. Verified on `example/` (video 787). Supersedes the crop rules of `PROBLEM_PIPELINE.md` sections 3-4 where they differ.
**Scope:** `problem_extractor/` (extraction, crops, metadata), `problem_extractor/reid_problem.py` (inference + eval on the problem set).

## 1. Tracking file, verified format (`tracking_all/<id>/<id>.txt`)

107 whitespace-separated columns per line, every line (checked on all 3831 lines of 787):

| cols | meaning | status |
|---|---|---|
| 0 | frame (1-based in the file? starts at 2 for 787; see section 6) | used |
| 1 | track id (hypothesis id) | used |
| 2-5 | x y w h, `x,y` = top-left corner (matches eval `bbox_x,bbox_y` exactly) | used |
| 6 | score | used |
| 7 | category (5, 6, 10 seen) | used, kept as text |
| 8 | constant `-3.4e38` on every line | ignored |
| 9 | constant `-1` on every line | ignored |
| 10-102 | **31 keypoints, each a triple `x y visibility`**. Missing keypoint = `-1 -1.00 0.00`. Visibility is `0.00` or `1.00` only | used |
| 103-106 | `vx vy svx svy` (tracker velocity; assumed to be the tracker's Kalman state, to confirm) | used |

- Keypoint `k` (0..30) is columns `10+3k`, `11+3k`, `12+3k`.
- **Visible** = visibility != 0 (the user's rule). Per line 0..18 keypoints are visible (checked).
- Frames: tracks have gaps (43 of 132 tracks), so a lost track has **no box** in its lost frames.

## 2. Eval swaps file, verified format

`<id>_vehicle.swaps.txt` is **one line with several records** (the file has 2 lines, 18 records):
`"<path>" <frame> <hypo> vehicle <bbox 4 ints> <flags> <confidence>`. The current parser reads only the first record of a line (`_QUOTED_SWAP` is anchored with `^`). Fix: find all records on each line.

**Two records per swap event.** The 18 records of video 787 are 9 events: per hypothesis the records come in pairs (a, b) = (the last frame where the hypothesis carries the old GT label, the first frame where it carries the new one); between a and b the label changes (787: h58 265/282 label 34 -> 26, h123 494/498 67 -> 69, h132 537/543 59 -> 54, h173 705/706 86 -> 87 and 713/714 87 -> 86, h175 709/714, h176 729/730, h188 761/762, h197 780/782). Labels = annotation id by IoU >= 0.5 at the frame. The swap problem is built per pair with T = b (see item 0 of section 6 and docs/PROBLEM_PIPELINE.md section 2).

Frame numbers in the eval files and the tracking files are the same numbering: swap at frame 265 hypo 58 has the tracking box `1281 645 108 37` at frame 265 exactly.

## 3. Lost flag (per track, per frame)

For track `h` and frame `f` with a box in the tracking file:
- `gap_before` = frames since the previous box of `h` (`f - prev - 1`, 0 when contiguous).
- A crop frame `f` is **lost** when `f` has no box for `h` (the crop uses the nearest box as Kalman anchor, see section 4). The history crop set below records `lost` on the frames the track was missing.

Rule: a track is **lost at t** when it has no box at t and has boxes both before and after t. Per crop: `lost` (bool), `gap_frames` (number of missing frames between the last seen box and t, 0 if seen).

## 4. Crops per problem (swap and switch)

For an event at frame T with involved hypos H:

1. **History crops:** for each `h` in H, frames `[T-60, T+60]` (`window_frames: 60`). Frames with a box get a crop; frames without a box get no crop but are counted as lost (their `lost` flag is stored on the next crop's `gap_frames`, and the run records `lost_frames` per track). Apply `min_track_crops` (default 2, config) to the history track: a history track with fewer crops is dropped and listed in `identity_notes`.
2. **Candidate crops:** every other track `c` (not in H) with a box at T, one crop at frame T, role `candidate`. Accept/reject rules as now (cut by edge, too small).
3. **Motion prediction (per history track, stored once in the track), decided by the user:** `kalman_pred_box` is the predicted box at the re-acquisition frame, not at T. Rule: take the last box of the track strictly before the gap that contains T (`f_last < T`, with a gap between `f_last` and the next box). Velocity = finite difference of the box centre over the last 5 contiguous boxes before that gap, in image pixels per frame (`kalman_source: "box_history"`). Predicted box = `b_last + v*(T - f_last)`, same w, h. If there are fewer than 2 contiguous boxes, or no box before T, `kalman_pred_box` is null. Tracker velocity columns 103-106 are stored per crop only, not used for prediction (audit: they predict worse than the last box, median 244 px vs 119 px on 787).
4. Crop size 224 letterboxed as now. Each crop is a copy per problem, as now (`crops/<problem_id>/<track>/<frame>.jpg`).

## 5. Metadata v2 (per video `problem_set_v2/videos/<id>/meta.json`)

Readable by `reid_eval_kit/reid_data` (track `identity_id`, crop `crop_file`, `frame`, `keypoints.visible`). Extra fields are ignored by the kit loader; `parse_keypoints` reads `keypoints.visible` as a 31-long boolean list.

```json
{
  "video_id": "787",
  "n_crops": 1234,
  "n_tracks": 56,
  "crop_params": {"size": 224, "window_frames": 60, "min_box_px": 32, "min_track_crops": 2,
                  "effective_fps": 30.0, "image_size": [1920, 1080]},
  "tracks": [
    {
      "track_id": "787_swap_1_58",
      "tracklet_id": "787_swap_1_58",
      "problem_id": "787_swap_1",
      "kind": "history",
      "hypo_id": 58,
      "identity_id": "26",
      "label_source": "swap_gt",
      "lost_frames": [240, 241],
      "kalman_pred_box": [1290.0, 640.0, 108.0, 37.0],
      "kalman_source": "tracker_velocity",
      "crops": [
        {
          "frame": 265, "crop_file": "crops/787_swap_1/58/265.jpg",
          "bbox": [1281.0, 645.0, 108.0, 37.0],
          "frame_offset_to_event": 0, "role": "event",
          "lost": false, "gap_frames": 0,
          "velocity": [-9.9, -0.48, -15.3, 0.15],
          "keypoints": {"n_total": 31, "n_visible": 15, "visible": [true, false, "..."],
                        "visible_indices": [0, 2, 3, "..."]},
          "crop_transform": {"pad_x": 0, "pad_y": 0},
          "timestamp_s": 8.833333
        }
      ]
    },
    {
      "track_id": "787_swap_1_c17",
      "tracklet_id": "787_swap_1_c17",
      "problem_id": "787_swap_1",
      "kind": "candidate",
      "hypo_id": 17,
      "identity_id": null,
      "label_source": "unknown",
      "crops": [ { "frame": 265, "role": "candidate", "lost": false, "...": "same fields" } ]
    }
  ],
  "rejected_crops": [],
  "identity_notes": [],
  "label_source_counts": {},
  "source": {"tracking_file": "...", "video_file": "...", "eval_files": ["..."], "mode": "predictions_v2"}
}
```

Notes on the example:
- `visible` has 31 entries; `visible_indices` lists the ones that are true.
- History crops carry `lost` and `gap_frames`; candidates have `kind: candidate` and one crop.
- `identity_id` for a history track: as now (switch: `switch_gt`, swap: `swap_gt`, else null). For a candidate: the GT of its hypo if `list_associations` has exactly one GT for it (`label_source: assoc_gt`), otherwise null (`unknown`).
- A candidate track id must never be the same track as a history track of the same problem.

## 5b. Labels and evaluation scope (decided by the user)

- **Crop label = GT id from the annotation (`annotation/<id>.xml`, CVAT XML).** For each crop, the annotation box at the same frame with the best IoU with the tracking box; label = that annotation's track id when IoU >= 0.5, else null with `label_source: "unlabelled"`. Replaces `swap_gt`, `switch_gt`, `assoc_gt` for all crops (history and candidate). The association labels are kept in the track as `assoc_gt_ids` for reference only.
- **Evaluation scope = per problem.** Query = the history crops of one problem; gallery = the candidate crops of the same problem at frame T. Crops of different problems are never pooled, so the copy-per-problem duplicates do not give trivial positives.
- **Query scope (decided, stage 2b).** A query is a history track. Its query crops are its history crops with frame <= T (the event frame); crops after T are not query crops. A history track with no crop at or before T is not a query and is counted as skipped (reason "no history crop at or before T"). The query identity is the most frequent `identity_id` among the query crops (ties go to the smaller id); a track whose query crops have no identity is skipped (reason "no identity on history crops at or before T").
- **Pair labels (decided, stage 2b).** A pair is (history crop, candidate crop) of one problem, using the same history crops as the query (frame <= T). Positive when both crops have the same non-null `identity_id` (per crop); negative when both are non-null and different; a pair with a null identity on either crop is excluded and counted. The pair AUC is reported with these labels.
- **Lost (decided, stage 2b; kept).** A query is reported as "any gap in window" when any of its history crops, anywhere in the window (before or after T), has `lost` = true. This is not the per-crop definition of section 3. Recorded in the run config as `lost_definition: "any gap in window (not the contract per-crop rule)"`.
- **Preprocessing (decided, stage 2b).** Letterbox only: the crops are embedded as stored (224x224 letterboxed). Recorded in config.yaml and in the report.

## 6. Open points (not decided here)

0. **Switch K (decided by the user: K is a ground-truth id).** The first number in `significant_switchs` (K, e.g. 64 in `64: 142-->158`) is an annotation track id, not a frame, and `frame_base` does not shift it. The switch frame T is the first frame of h2 (the second hypo) in the tracking file, after `frame_base`. `hypo_ids` = [h1, h2] and `gt_ids` = [K]. If h2 has no box, the problem is kept with `frame: null` and `note: "switch hypo <h2> has no box"`, and has no crops. With a frame, the switch crops follow the swap rules of section 4 (history of h1 and h2 within the window, candidates at T; query crops at or before T as in section 5b). For each switch the GT ids of h1 and h2 from `list_associations` are logged with whether K is among them (`switch_gt_mismatches` in `problems/summary.json`). A mismatch changes neither the frame nor the labels.
   Observed on 787 (recorded, not changed): all 5 switches are logged as mismatches. Relative to the annotation id that the hypos overlap, K is +1 for switches 64 (142-->158, T=627; annotation 65), 69 (30-->41, T=207; annotation 70) and 85 (173-->175; annotation 86), and +2 for 93 (188-->194; annotation 95) and 105 (216-->222; annotation 107). The offset is not the same for all switches. The crop labels of the hypos are 65 for 142 and 158, and 70 for 30 and 41. The mapping from K to the annotation numbering is still open.
   **Swap frame (problems_version 2).** The swaps file has two records per event (section 2): the last frame with the old label (a) and the first with the new label (b). One `swap` problem per pair, `frame` = b, `last_old_frame` = a; the history of the swap is the frames before b (it contains a), the post-event frames start at b. A lone record (no partner on the next tracked frame of the hypothesis) is kept as an event at that frame with a note and a warning; pairing resumes at the next record, see docs/PROBLEM_PIPELINE.md section 2. The track set checks the event against the crop labels (`event_check`, docs/FULL_EVAL.md section 3.2.1). Until version 2 every record was its own problem with T = the record, so the problems at a had no label change at T.

1. Frame base: tracking frame 0 may be the first video frame. The example's tracking starts at frame 2 and the eval numbers match the tracking, so the code uses the file's numbers as video frame indices. Confirm with the real video (`frame_base` config).
2. Velocity columns 103-106: confirm they are the Kalman state of the tracker (and whether `vx,vy` is per frame).
3. Column 8 (`-3.4e38`) and column 9 (`-1`): constant in this file. If they are a quality or association value on other files, they are still ignored.
4. Video file: the example has no video. Tests use `/tmp/pe_test/videos/787.mp4`, a synthetic video at 1920x1080 (the real 787 frame size) with the tracked boxes drawn (not real images).

## 7. Real output (video 787, from the full synthetic run)

(Written before problems_version 2: one swap problem per swaps-file entry, so `787_swap_1` is the entry at frame 265. With version 2 the 18 entries give 9 swap problems at the first new frame, e.g. `787_swap_1` = hypo 58 at T = 282, `last_old_frame` 265.)

Generated by `problem_extractor` on `example/` with the synthetic video; the file is
`<out_dir>/problem_set_v2/videos/787/meta.json`. Keypoint lists are shortened: `visible` has 31 booleans.

Video header (abridged): `video_id` 787, `n_crops` 338, `n_tracks` 119 (28 history, 91 candidate),
`crop_params` {size 224, window_frames 60, min_box_px 32, min_track_crops 2, effective_fps 30.0,
image_size [1920, 1080]}, `label_source_counts` {annotation_iou: 338},
`source.mode` "predictions_v2".

History track, 2 of its 3 crops (`787_swap_1_58`, problem `787_swap_1`, hypo 58):

```json
{"track_id": "787_swap_1_58", "tracklet_id": "787_swap_1_58", "problem_id": "787_swap_1",
 "hypo_id": 58, "kind": "history", "identity_id": "34", "label_source": "annotation_iou",
 "assoc_gt_ids": [26, 34], "lost_frames": [266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281],
 "kalman_pred_box": null, "kalman_source": null,
 "crops": [
  {"frame": 264, "crop_file": "crops/787_swap_1/58/264.jpg", "identity_id": "34", "label_source": "annotation_iou",
   "frame_offset_to_event": -1, "bbox": [1310.0, 646.0, 129.0, 37.0], "crop_transform": {"pad_x": 0, "pad_y": 80},
   "role": "window", "lost": false, "gap_frames": 0, "velocity": [29.0529, -4.94196, 59.9336, -21.2677],
   "keypoints": {"n_total": 31, "n_visible": 2, "visible": ["31 booleans"], "visible_indices": [6, 14]},
   "timestamp_s": 8.8},
  {"frame": 265, "crop_file": "crops/787_swap_1/58/265.jpg", "identity_id": "34", "label_source": "annotation_iou",
   "frame_offset_to_event": 0, "bbox": [1281.0, 645.0, 108.0, 37.0], "crop_transform": {"pad_x": 0, "pad_y": 74},
   "role": "event", "lost": false, "gap_frames": 0, "velocity": [25.4054, -0.692755, 48.4242, -14.4094],
   "keypoints": {"n_total": 31, "n_visible": 0, "visible": ["31 booleans"], "visible_indices": []},
   "timestamp_s": 8.833333}
 ]}
```

Notes on this entry:
- `lost_frames` lists the window frames with no box between the track's first and last box (here 266-281,
  the gap before the box at 282). The track has no motion box, because only one box lies before T in the
  contiguous run.
- `velocity` is the raw tracker value (columns 103-106), kept for reference only.
- The crop at frame 264 has `gap_frames` 0: the gap starts after it.
