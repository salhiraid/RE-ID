# Car Dataset Creation Pipeline — Spec

**Source:** `dataset_creation_pipeline.png` (pipeline) and `eval.png` (evaluation protocol), both in `/home/raidcsal/workspace/`.
**Owner agent:** `dataset-builder` (Opus, writes the code). Reviewed by `study-planner`.
**Status:** v0.1 — spec from diagrams and code snippets. Waiting for sample files (see section 8).

## 1. Inputs (on the remote dataset server)

Repository layout (paths are configurable, never hard-coded):
```
<dataset_root>/
  videos/       <video_id>.mp4   (extension may be .mP4 — match case-insensitively)
  annotations/  <video_id>.xml   CVAT video XML (tracks with box per frame)
  calibration/  <video_id>.xml   camera calibration (MESTA equipment parameters)
```
- A video is **usable only if all three files exist** for its `video_id`.
- Videos are selected in a **random order with a fixed seed**.

## 2. Pipeline steps

Each step lists its conditions (the dashed boxes in the diagram). A rejected item goes to the removal log with a reason.

| # | Step | Conditions | Removal reason code |
|---|---|---|---|
| 1 | **Select videos** — random order, fixed seed, calibrated only | All three files exist | `missing_file` |
| 2 | **Cut out each vehicle** — square 224×224 crop | Vehicle visible in the frame; box ≥ 32 px wide AND tall; not inside an ignore zone | `not_visible`, `too_small`, `ignore_zone` |
| 3 | **Place on road** — ground point from box bottom using calibration; distance to camera in metres | Trusted only if the box is not cut by the image edge; 3D position computed | `cut_by_edge`, `no_3d_position` |
| 4 | **Find viewpoint** — from driving direction over frames | Speed > 1 m/s; gives front / side / rear | `speed_too_low` (viewpoint = `unknown`, image kept unless the filter needs it) |
| 5 | **Keep what we need** — class and zone filters | Class = car (motorcycles and trucks removed); distance < 50 m (configurable) | `wrong_class`, `outside_zone`, `no_3d_position` |

**Output:** a clean car dataset. Each image has: `image_id`, `video_id`, `track_id`, `frame`, `class`, `x_road`, `y_road`, `distance_m`, `viewpoint`, `occlusion`, `crop_path`, `split` (empty until the Phase 2 split).
Plus `removed.csv`: every removed image, with `video_id`, `track_id`, `frame`, and `reason`.

## 3. 3D position (road plane)

Based on the snippet from our existing code:

```
if road_side == 'verge':   ground_x = x + w/4
else:                      ground_x = x + 3*w/4     # central
ground_y = y + h
point_road = camera.projectinv(ground_x, ground_y, Plane(point=[0,0,0], normal=[0,0,1]))
distance_m = ||camera.extrinsics.translation - point_road||
```

- The camera model is the pinhole model from the calibration code (`Parameters`, `Camera`, `Plane`), copied into `src/dataset_builder/calib.py`. **The pipeline must not import the internal modules `.safe_common` or `evalPerfs_CNN`.**
- **Known inconsistency to resolve:** the snippet uses `w/4` for verge and `3w/4` for central. The existing `get_distance_from_camera` uses `0.25` (verge receding), `0.75` (verge approach), and `0.5` (central). Decision needed (see section 8). Until decided, the snippet's rule is used and the choice is logged in the run config.
- Calibration per video: `calibration/<video_id>.xml`, parsed with `xml.etree`. Read `image_width` and `image_height` from the calibration and check they match the video. A mismatch is a hard error for that video.

## 4. Annotations

- CVAT video XML: `<track id label>` with `<box frame xtl ytl xbr ybr occluded outside keyframe>`.
- Labels are mapped with the existing class mapping (`adapt_cat_names`): `car`, `van`, `simple van`, `car_with_trailer`, `van_with_trailer` → car (to be confirmed, see section 8). `motorbike`, `motorcycle`, `bicycle`, `bus`, `truck`-types → other classes, removed by step 5.
- `outside="1"` boxes are not used.
- `zone_a_ignorer` / `ignore_region` boxes define ignore zones for step 2.
- Occlusion = the CVAT `occluded` attribute.

## 5. Viewpoint

- Driving direction and speed: line fit through the `(x_road, y_road)` of the track within ±0.5 s of the frame. Two neighbouring frames are not enough: at 25 fps and 10 m/s, 0.5 px of box jitter gave a median error of 5° and flips by 180°; the fit gives 0.2° (synthetic camera).
- View angle (`view_azimuth_deg`) = angle from the driving direction to the **line from the vehicle to the camera** in this frame, signed: 0 = front, 90 = left side, -90 = right side, ±180 = rear. It changes while a car drives straight past the camera.
- `|angle|` ≤ 45° → `front`, ≥ 135° → `rear`, otherwise `side` (`view_bin`). Speed ≤ 1 m/s, or fewer than 2 usable positions → `unknown`.
- The window, 1 m/s and the angle bins are config values (`viewpoint` in `configs/dataset_generator.yaml`).
- Generator 0.1.0 measured the angle from the camera's optical axis, without a sign. `crop_params.generator_version` in `meta.json` tells which one a set holds; run the generator again to correct an old set. Crops, boxes, positions and distances are the same, so extracted templates stay valid.

## 6. Output format

- Crops: `crops/<video_id>/<track_id>_<frame>.jpg`, square 224×224, padded (not stretched). Store the box used in `removed.csv`/metadata.
- Metadata: `metadata.parquet` or `metadata.csv`, one row per kept image, columns listed in section 2.
- `run_config.yaml` (copied into the output), `run_log.txt`, `summary.json` (counts per step per reason).
- Data is written to the **output directory given by config**, never inside the git repository.

## 7. Evaluation difficulty axes (from `eval.png`, for later use)

The evaluation protocol encodes every crop pair (same object or not) and bins metrics on four axes:
- **Δ position** — 3D distance between the two crops' vehicles.
- **Δ azimuth** — difference in viewpoint angle (section 5), wrapped to 0..180°.
- **Occlusion** — occlusion status of the pair.
- **Keypoints** — keypoint-based difficulty. **Requires keypoint data that the pipeline above does not produce.** Source needed (see section 8).

Per-video results per bin, aggregated over all videos with confidence intervals, then a report with curves, heatmaps and failure cases. Thresholds for the validation video are fixed once and reused. This is added to `docs/PLAN.md` as section 2.6.

## 8. Open questions (needed before the code is written)

1. **Sample files:** one `video`, `annotation`, and `calibration` XML, from the same `video_id`. The calibration sample must include the image size.
2. **Centre-road ground point:** which convention is correct — `3w/4` for central (snippet) or `0.5` (existing function)? And for verge approach, `0.25` (snippet) or `0.75` (existing function)?
3. **Class mapping:** should `van` / `simple van` count as `car`?
4. **Distance threshold:** confirm `< 50 m`.
5. **Keypoints:** where do they come from (detector, annotations, or another tool)? The evaluation needs them.
6. **Remote access:** is the dataset server mounted on this machine, or should the agent run where the data is?
7. **Frame rate:** how do we get fps per video (calibration, video metadata, or annotation)?
