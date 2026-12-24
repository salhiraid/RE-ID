---
name: internal-dataset
description: Build the small, labelled multi-view internal re-ID training set from our own ANNOTATED videos (dataset_generator output or a track_set) - vehicle id, view angle, distance, colour, body type, look-alike groups, review sheets, train/val by video. Use when asked to create, build, balance, review or correct the internal dataset, internal_dataset, look-alike groups, or to choose which videos may be used for training. For images without annotation use internal-dataset-from-images.
---

# Internal dataset from annotated videos

Run from the repo root on the GPU server. Design, columns and limits: `docs/INTERNAL_DATASET.md`.

## 1. Choose training videos that the evaluation never sees (do this first)

`full_eval` puts every eligible video in validation or test. Training on any of them makes every later number worthless. Write the ids of the videos kept
for training in a text file (one per line; whole sites if possible, 20 to 30 % of the videos, day and night), then make the evaluation split in a NEW work folder:

```bash
python -m problem_extractor.full_eval --config <yaml> --encoder encoders.fastreid:encode --model-name fastreid --work <new work> \
  --holdout-videos train_videos.txt --steps split
```
Split files are frozen: never edit one. If all results so far use an older split, tell the user that the old and new numbers are not comparable.

## 2. Colour / type classifier (once, optional but recommended)

```bash
export REID_WEIGHTS=$PWD/models/veri_sbs_R50-ibn.pth REID_REPO=$PWD/external/fast-reid REID_DEVICE=cuda
python -m internal_dataset probe --veri $VERI_ROOT --out /data/internal/probe.npz
```
Needs `train_label.xml` in the VeRi folder. It prints the accuracy on held-out vehicles; below about 0.85 for colour, say so and rely on the review.

## 3. Build

Copy `configs/internal_dataset.yaml` out of the repo, set `source.root` (the track_set, or the dataset_generator output), `out_dir` (outside git, new),
`exclude_splits: [<new work>/split/eval_split_v1.json]`, `probe`. Then:

```bash
python -m internal_dataset build --config /data/internal/v1.yaml
```
Check in the printed summary: no exclude warning, `train_vehicles` (aim for 300 to 800), `with_lookalike_in_video` (the useful ones: more is better), `median_azimuth_span`
(below 20 degrees the set is not multi-view: use more videos where vehicles turn or pass close to the camera), `colours` (one colour above half = add videos).

## 4. Review (a person, or the `dataset-curator` agent if the user allows it to see the images)

Open `sheets/index.md`. Every row is one vehicle, look-alikes are next to each other. Correct `vehicles.csv`, never the images:
`keep` = 0 for a mixed or unusable row, `merge_into` = pid when two rows are one vehicle, `gid` for a wrong group. Training applies the corrections when it loads the set.
`build` refuses a non-empty `out_dir`, so corrections cannot be overwritten by accident.

Next step: skill `internal-train`.

## Tests (no GPU, no data)

```bash
python -m unittest discover -s internal_dataset/tests -t .
```
