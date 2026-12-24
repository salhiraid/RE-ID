# Internal re-ID dataset and training with it

Code: `internal_dataset/` (build, calibrate, probe), `distill/internal.py` (batches, metrics), configs `configs/internal_dataset.yaml` and `configs/distill/internal/`.
Loose photos without video: `docs/IMAGE_DATASET.md`.
Skills: `internal-dataset`, `internal-dataset-from-images`, `image-dataset`, `internal-train`. Agents: `dataset-curator`, `reid-trainer`.
Status: implemented and tested on synthetic data on a CPU. **Nothing here has seen a real video, the real teacher or a GPU yet** (section 8).

## 1. What was missing

| # | Finding in the existing code | Consequence | What was done |
|---|---|---|---|
| 1 | The students train on VeRi-776 only. The output of `dataset_generator` is never used for training. | The model never sees our cameras or our look-alikes. | This dataset, and `data.internal` in `distill` |
| 2 | `view_azimuth_deg` compared the driving direction with the camera's **optical axis**, not with the line from the vehicle to the camera, and dropped the sign. A car driving straight past the camera got 0 degrees "front" in every frame, while it really turns from -9 to -56 degrees. | It could not be used to pick different views, and in the azimuth bins of the eval kit all pairs of one straight track landed near 0. | **Fixed** in `dataset_generator` 0.2.0 (`docs/DATASET_PIPELINE.md` section 5). Sets built before must be generated again; the kit warns about them. The builder computes the angle itself, so it works on old sets and on a `track_set`. |
| 3 | `full_eval` puts every eligible video in validation or test. | Any internal training video would leak into the evaluation. | `--holdout-videos` in `full_eval` and `make_split`; `exclude_splits` in the builder |
| 4 | Random identities in a batch, all frames of a track kept. | Easy negatives and near-duplicates; a swap happens between similar cars in one video. | Look-alike batches, different views only |
| 5 | The relation loss copies the teacher's similarities, also where the teacher confuses two look-alikes. | The student learns the mistake we want to correct. | `loss.relation_fix` |
| 6 | `best.pth` is the epoch with the best VeRi mAP. | Not the best epoch for our cameras. | `eval.select`, internal validation videos |
| 7 | Student input 256 x 128 (a standing person); `full_eval` letterboxes by default while training images are not letterboxed. | A wide car uses a third of the input height. | 160 x 160 in the internal configs; use `--preproc unpad_stretch` for students |

## 2. Two kinds of label

- `pid`, **the same vehicle**: the training identity. From the annotation, or found by tracking and similarity (section 4).
- `gid`, **look-alikes**: different vehicles of the same model and colour. They decide which vehicles meet in a batch.

Grouping "same model + same colour" as ONE identity must not be done: the model would be trained to ignore the details that separate two similar cars, which is what a swap
needs. The same group used as hard negatives trains the opposite.

## 3. Labels per vehicle

| Label | Source | Trust |
|---|---|---|
| identity `pid` | CVAT id, or `identity_id` of a track_set | annotation |
| view angle, 8 sectors | road position and distance of the metadata: the camera position is solved from them, the driving direction is fitted over +-0.5 s | good while the vehicle moves; no value when it stands still |
| view angle without calibration | estimated from the encoder feature, fitted by `calibrate` | see the measured `view_median_error_deg` |
| position, distance, box size, occlusion | metadata | as good as the calibration |
| colour (8) | pixels of the body compared with the road, times a classifier fitted on the VeRi colour labels | `probe` prints the accuracy; unknown at night (monochrome video) |
| body type (9: sedan, suv, van, ...) | classifier fitted on the VeRi type labels | `probe` prints the accuracy |
| relative size | box height x distance / median of the video | separates vans and trucks from cars |
| look-alike group `gid` | encoder similarity, only between compatible colours and sizes | review it |
| make, model, years | `describe`: a vision-language model on your own server (`work` and `vlm` in the config); written to `vehicles.csv` | `ask` measures it on loose photos; else check the sheets |

VeRi-776 ships colour and type labels in `train_label.xml` (`colorID`, `typeID`), which answers the open question of `docs/PLAN.md` Phase 2. Check that your copy has the file.

## 4. How a set is built

1. Read the crops, drop every video of an evaluation split.
2. Vehicles. *Annotated:* the annotation. *Images only:* tracks are cut wherever two boxes touch and at every gap (the only moments a tracker can change vehicle), then where the
   look changes; the parts are joined inside one video when their similarity is above the calibrated threshold, never when both are visible in one frame. Of two look-alikes in
   a video that were never seen together, only one is kept: they may be one vehicle found twice.
3. Per vehicle at most 12 crops, as different as possible in angle, distance, visible keypoints and time. A vehicle with fewer than 4 different crops is dropped.
4. Colour, type, size, look-alike groups. The similarity for "look-alike" is measured: as similar as one vehicle is to itself in another view.
5. At most 800 vehicles, balanced over videos and colours. A chosen vehicle brings its look-alikes of the same video along.
6. Train / val by whole sites (or videos).
7. Export: `images/`, `crops.csv`, `vehicles.csv`, `sheets/`, `summary.json`, `build_config.yaml`.

Corrections are made in `vehicles.csv` (`keep`, `merge_into`, `gid`) and applied at loading. `colour`, `type` and `note` are information only; training does not read them.

**Images only** needs `calibrate` on annotated videos first. It hides the annotation, runs the same steps and keeps a threshold only if at least 95 % of the joined pairs
are right. If no threshold reaches that, it stops.

## 5. Commands

Videos for training must leave the evaluation first (new work folder; old and new results are then not comparable):

```bash
python -m problem_extractor.full_eval --config <yaml> --encoder encoders.fastreid:encode --model-name fastreid --work <new work> --holdout-videos train_videos.txt --steps split
```
```bash
python -m internal_dataset probe --veri $VERI_ROOT --out /data/internal/probe.npz
```
```bash
python -m internal_dataset build --config /data/internal/v1.yaml
```
For images without annotation, before `build`:
```bash
python -m internal_dataset calibrate --config /data/internal/annotated.yaml --out /data/internal/calibration.npz
```
Optional, before `build`: make, model and years per vehicle from a vision-language model on your own server (3 images per vehicle; set `work` in the config, see
`docs/IMAGE_DATASET.md` section 3). It fills `name`, `make`, `model`, `years` in `vehicles.csv` and keeps different models out of one look-alike group:
```bash
python -m internal_dataset describe --config /data/internal/v1.yaml
```
Every option is explained in `configs/internal_dataset.yaml`; `--set key=value` overrides one.

## 6. Training strategy

```bash
bash scripts/train_distill.sh configs/distill/internal/int_osnet_ain_x0_5_e128.yaml --set data.internal.root=/data/internal/v1 --set data.label_map=experiments/label_map.json
```

| Config | Backbone | Embedding | Deployed parameters |
|---|---|---|---|
| `int_osnet_x0_25_e128` | OSNet x0.25 | 128 | 0.14 M |
| `int_osnet_ain_x0_5_e128` | OSNet-AIN x0.5 | 128 | 0.53 M |
| `int_osnet_ain_x0_5_e256` | OSNet-AIN x0.5 | 256 | 0.50 M (no extra embedding layer) |

OSNet-AIN is the same network with instance normalisation, made for training on some cameras and running on others. Start with `int_osnet_ain_x0_5_e128`.

- **Batch** = 10 x 4 VeRi images + 12 x 4 internal images. VeRi gives real multi-view identities over 20 cameras, our set gives our cameras and our look-alikes. Internal vehicles come
  in teams of up to 3 look-alikes of one video, with images from different sides. Two look-alikes of different videos never meet, because they may be the same car on another day.
- **Losses**: imitation of the teacher (feature, relation, logits), plus identity and triplet loss from the labels. A circle loss, which pulls towards fixed similarity
  values, is available as an option (`loss.weights.circle`). Internal vehicles have their own classifier (`student.internal_scale`) and no logit imitation: the teacher has no class for them.
- **`relation_fix`**: where the labels show that the teacher finds two different vehicles as similar as two images of one vehicle, that pair is not copied.
  This repairs only a part of the damage (section 8), so measure the teacher on the internal set first and compare with `loss.weights.relation=0`.
- **Augmentation** copies our images: low resolution, motion blur along the road, compression, and another vehicle of the same video covering one side (the moment of a swap). No hue change:
  colour is identity.
- **Model choice** (`eval.select`) on the internal val videos, pairs inside one video only: `int_tar1` (TAR at FAR 1 %), `int_tar1_hard` (against look-alikes only), `int_top1`,
  `int_top1_hard`.

Order of the experiments and the ablation: skill `internal-train`. The final judge is the recovery evaluation (corrected against harmed decisions), not mAP.

## 7. Next steps once this works

1. Fine-tune the teacher on the internal set before distilling, if `distill.internal --teacher` shows that it is weak on our look-alikes: a student rarely beats a wrong teacher.
2. Mine the vehicles of the held-out videos on which the first student fails, and add them to the next version of the set.
3. Use colour and type as a veto in the tracker when both sides are certain (`docs/PLAN.md` Phase 4).

## 8. What is verified, and what is not

Verified on a CPU with synthetic data (`internal_dataset/tests`, `distill/tests/test_internal.py`):

- The metadata is read as `dataset_generator` and `track_dataset` really write it (both run on a fake video): camera position within 0.3 m, view angle within 3 degrees.
- On a drawn road scene with known answers: identities, colours, view selection, look-alike groups, split by video, evaluation videos excluded, hand corrections.
- Image-only mode on tracks whose ids were swapped between look-alikes: all pairs were one vehicle (the test asks for 95 %). Without the cut where boxes touch, and nothing else changed,
  it was 56 %: the encoder does not see a swap between two similar cars.
- Build, training, resume, best checkpoint, use as `encoders.student`. Runs made before this change resume, and training without `data.internal` computes the same loss as before.

A small ablation on the drawn scene (OSNet x0.25 from random weights, 210 steps, vehicles of unseen videos). It shows which parts deserve a run on real data. **It does not predict real
numbers**: the teacher is a fake one that sees paint and side but hardly the individual.

| Relation term (3 seeds, triplet loss) | TAR at FAR 1 % | AUC against look-alikes |
|---|---|---|
| none | 0.46 (0.34 - 0.61) | 0.70 |
| copied with `relation_fix` | 0.19 (0.18 - 0.20) | 0.61 |
| copied as it is | 0.12 (0.09 - 0.16) | 0.58 |

With 2 seeds each: triplet was better than circle (TAR 0.38 against 0.17), classifier scale 16 better than 64 (look-alike AUC 0.62 against 0.52), and look-alike batches showed **no** gain over random
batches (0.62 against 0.65). They stay in the recipe because swaps happen between look-alikes, but this has to be proven on real data: run `no_lookalikes`.

Not verified, needs the server:
- everything on real images: accuracy of colour, type, view estimate, look-alike groups, and whether the FastReID teacher is good enough for the image-only mode;
- the defaults marked "(untuned)", all loss weights and the learning rate;
- that internal data improves the tracker. This is the hypothesis to test with the ablation, not a result.

Open questions for the user:
- **Licence.** VeRi-776 is distributed for research; the teacher and every student distilled from it depend on it. Check this before a product uses the weights.
- **Privacy.** The `dataset-curator` agent looks at images of our traffic videos. It must only be used if that is allowed for this data.
