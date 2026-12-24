---
name: internal-train
description: Train the small re-ID students (OSNet x0.25 / x0.5, 128-d or 256-d) on VeRi plus our internal dataset, run the ablation, choose the model with our own validation videos and check it on the tracking errors. Use when asked to train with internal data, improve the training strategy, use look-alike batches, circle loss, relation_fix, run distill.internal, or compare internal and VeRi-only students.
---

# Train a small student with internal data

Needs: a reviewed internal set (skill `internal-dataset`), and VeRi, the teacher and the label map as in skill `distill-train` steps 0 and 1. Why each setting: `docs/INTERNAL_DATASET.md` section 6.

## 1. References first

```bash
python -m distill.internal --root $INTERNAL --teacher --device cuda --out experiments/teacher_internal.json
python -m distill.internal --root $INTERNAL --checkpoint experiments/<best VeRi-only student>/best.pth --device cuda
```
If the 2048-d teacher is already weak on `int_tar1_hard`, copying it cannot solve our swaps: the labels must (loss terms id and triplet).
Then run `no_relation` (step 3) early: on synthetic data, copying the similarities of a teacher that confuses look-alikes made the student clearly worse.

## 2. Train

```bash
bash scripts/train_distill.sh configs/distill/internal/int_osnet_ain_x0_5_e128.yaml --set data.internal.root=$INTERNAL --set data.label_map=experiments/label_map.json
```
`best.pth` is the epoch with the best `int_tar1` on the internal val videos. Watch the first epochs: `triplet` and `id` must fall, `int_tar1_hard` must rise. The numbers in the
configs are untuned.

## 3. Ablation: one change at a time, 2 seeds each, same internal set

| run | change against the full recipe |
|---|---|
| veri_only | `configs/distill/osnet_x0_5_e128.yaml` (measure it with `distill.internal`) |
| full | none |
| no_lookalikes | `--set data.internal.team=1` |
| copy_teacher | `--set loss.relation_fix=false` |
| no_relation | `--set loss.weights.relation=0` |
| circle | `--set loss.weights.circle=1 --set loss.weights.triplet=0` |
| portrait | `--set student.student_input='[256, 128]'` |
| no_generated | `--set data.internal.synthetic_max=0` (only for a set with generated views) |
| clean_images | `--set data.aug.low_res_prob=0 --set data.aug.blur_prob=0 --set data.aug.jpeg_prob=0 --set data.internal.occlude_prob=0` |

Give every run its own `--set id=...`. A difference smaller than the difference between the two seeds is not a result.

```bash
python -m distill.compare --teacher-internal experiments/teacher_internal.json --md experiments/compare.md
```

## 4. The decision: tracking errors, not mAP

Evaluate the two or three best students once on the evaluation split (skill `full-eval-run`), with the preprocessing they were trained with:

```bash
REID_WEIGHTS=$PWD/experiments/<id>/best.pth python -m problem_extractor.full_eval --config <yaml> --encoder encoders.student:encode \
  --model-name <id> --work <work with the hold-out split> --holdout-videos train_videos.txt --preproc unpad_stretch --device cuda
```
Compare `corrected` against `harmed` in the recovery report (skill `full-eval-recovery`), then the events. Choose thresholds on validation only.
