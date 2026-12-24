# Dataset format the loader reads (`reid_data/loader.py`)

```
DATASET_ROOT/videos/<video_id>/meta.json
DATASET_ROOT/videos/<video_id>/crops/<track>/<frame>.jpg        (BGR JPEG; paths in meta.json are relative to the video folder)
```
The crop JPEGs are needed only to export templates (`export_templates.py`, which checks they are 224x224 BGR) and for the optional match /
failure images. **The evaluation (`run_eval.py`, `evaluate.py`, `make_split.py`) reads only `meta.json`** and never opens a JPEG or checks a crop size.
Only `tracks[*].crops` of `meta.json` are used (never `rejected_crops` or `rejected/`). Fields read (missing optional ones are treated as unknown):

| level | required | optional |
|---|---|---|
| video | `video_id` (= folder name), `n_crops`, `tracks` | `site`, `pov`, `country`, `orient`, `time`, `calibration.available`, `crop_params.effective_fps`, `quality_params` |
| track | `track_id`, `crops` | `tracklet_id` (default `<video_id>_<track_id>`, **the object id**), `identity_id` (**the GT vehicle label**, see below), `label` |
| crop | `crop_file`, `frame` | `timestamp_s`, `crop_transform.pad_x/pad_y` (letterbox padding), `bbox_wh`, `position_road_m` + `position_reliable` + `distance_m`, `view_azimuth_deg`, `view_bin`, `occluded_annot`, `overlap_by_closer_box`, `keypoints` (`visible` or `points`), `quality` |

Backslashes in `crop_file` are normalised. `n_crops` must equal the number of kept crops (checked).

**Ground-truth identity (positives).** Two crops of the same video form a *positive* pair when they have the same identity label, and a
*negative* pair otherwise. The label is the track's `identity_id` when present, otherwise the track's `tracklet_id`. A track without
`identity_id` is reported at load time ("NOTE: n track(s) have no identity_id"); a track with neither field gets the default
`<video_id>_<track_id>` and is reported with a WARNING. Objects (tracklets) are still the unit of the per-object statistics, and the
object-balanced weights use identities. Tracker track IDs must not be used as the label: give the GT vehicle ID.

**Occlusion.** A crop is occluded if `occluded_annot` is true or `overlap_by_closer_box` > 0.3. When *neither* field is present the
occlusion is **unknown**: a pair with an unknown crop falls in the occlusion bin `unknown`, never in `both_visible`.

**View angle.** `view_azimuth_deg` is the angle from the driving direction to the line vehicle -> camera, signed: 0 = the front is seen, 90 = the left
side, -90 = the right side, 180 = the rear. The delta-azimuth bins use the difference wrapped to 0..180. Sets built with `dataset_generator` 0.1.0
(`crop_params.generator_version`) hold another angle, measured from the camera's optical axis: it does not change while a vehicle drives past, so
their delta-azimuth bins are wrong. The loader prints a WARNING for them. Do not compare these bins between old and new sets.

**Missing information.** Without calibration (`calibration.available` false) `position_reliable` is false, so the delta-position and
delta-azimuth bins are `unknown` for that video, and `make_split.py` says so (it does not require calibration unless `--require-calibration`
is given). Without keypoints the keypoint bins are `unknown`. The `plain`, per-site and site-matching evaluations do not use these axes.
Objects exist **inside a video only** (`tracklet_id` is per video).
