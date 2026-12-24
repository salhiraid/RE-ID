---
name: internal-dataset-from-images
description: Build an internal re-ID training set from vehicle crops WITHOUT annotation (a folder of images, or tracks from a tracker) - find which images are the same vehicle, group vehicles of the same model and colour, estimate the view angle, measure the label quality. Use when asked to pseudo-label, cluster or regroup vehicle crops, group the same model or colour, or use unlabelled images for re-ID. For loose photos without video use image-dataset.
---

# Internal dataset from images without annotation

For loose photos (no video, no track, no annotated videos to calibrate on) use the skill `image-dataset`: there a person confirms the pairs. This skill is for crops from videos.

Two different questions, never mix them:

- **Same vehicle** (`pid`): becomes the training identity. A wrong merge teaches the model that two cars are one, so precision matters more than quantity.
- **Same model and colour** (`gid`): a group of DIFFERENT vehicles that look alike. It is used to build hard batches. Using such a group as one identity would teach
  the model to ignore exactly what separates two similar cars, and would make swaps worse.

## 1. Calibrate on annotated videos (required)

The similarity that means "same vehicle" depends on the encoder and on our cameras. It is measured on annotated videos, not guessed:

```bash
export REID_WEIGHTS=$PWD/models/veri_sbs_R50-ibn.pth REID_REPO=$PWD/external/fast-reid REID_DEVICE=cuda
python -m internal_dataset calibrate --config /data/internal/annotated.yaml --out /data/internal/calibration.npz
```
Report `tracks_curve` / `crops_curve` (precision and recall per threshold) and `view_median_error_deg` to the user. "no similarity threshold ... could be established" is an answer, not
a bug: either more annotated videos are needed or the encoder cannot label these images. Do not lower `groups.target_precision` to get past it without telling the user.

## 2. Tell the tool what the file names mean

Knowing the video, the frame and the track makes the labels much better: two images of the same frame are surely different vehicles, a track is mostly one vehicle.

```yaml
source: {type: folder, root: /data/crops, pattern: '(?P<video>[^/]+)/(?P<track>[^/]+)/(?P<frame>\d+)\.jpg', fps: 25}
labels: images
calibration: /data/internal/calibration.npz
exclude_splits: [<work>/split/eval_split_v1.json]
out_dir: /data/internal_from_images_v1
```
Any of the three groups may be missing. Without a pattern nothing is assumed and only the encoder decides: expect fewer, less certain vehicles. `source.type: kit` with
`labels: images` ignores the annotation of a track_set and prints `checked_against_annotation`: run this once on annotated videos before trusting unlabelled ones.

## 3. Build and review

```bash
python -m internal_dataset build --config /data/internal/from_images.yaml
```
Then review the sheets as in skill `internal-dataset`, step 4. Here the review is not optional: look at ALL rows of the val split and at least 100 train rows, count the rows
that hold two vehicles, and give the user that number. Above 5 %, raise `groups.target_precision` and calibrate again.
