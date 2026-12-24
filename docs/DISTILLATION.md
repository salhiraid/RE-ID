# Distillation: FastReID teacher (2048-d) -> small student with a 128 / 256-d embedding

Code in `distill/`, configs in `configs/distill/`, encoder `encoders/student.py`, server wrapper `scripts/train_distill.sh`, skill `.claude/skills/distill-train`.
Phase 3 of `docs/PLAN.md` (3.2 students, 3.3 distillation, 3.5 losses). Status: the framework is implemented and tested on CPU with synthetic
data; nothing has been trained on real VeRi-776 yet (see section 10).

## 1. Design

- **Teacher**: FastReID SBS R50-ibn trained on VeRi-776 (`encoders/fastreid.py`, pinned commit 41c3d6f), frozen, run online under `no_grad` on the
  same augmented batch as the student. Output: the 2048-d BN-neck feature and 575 class logits.
- **Student**: backbone (torchreid OSNet, timm or torchvision) -> global average pool -> `Linear(C, embed_dim)` (only when `embed_dim` is set
  and differs from the backbone width C) -> BatchNorm1d neck (bias frozen, as FastReID's bnneck). The **deployed feature is the BN-neck output of size
  `embed_dim`** (`Student.encode`, `encoders.student`). Training-only heads sit on that feature: a classifier `Linear(embed_dim, 575)` and a
  projector `Linear(embed_dim, 2048)`.
- **Own small trainer**, not FastReID's FastDistill (which needs apex / faiss and only has a logit JS-divergence).
- Data: VeRi-776 in FastReID layout (`<root>/image_train|image_query|image_test/<pid>_c<cam>_*.jpg`), P x K identity batches.

## 2. The embedding-size study (why 128 and 256)

The tracker keeps an embedding per crop per track; its size sets memory, matching cost and the tolerance of INT8 quantisation. 256 is the
maximum we allow (`student.embed_dim` above 256 is refused unless `allow_large_embed: true`). The study trains the same backbone twice,
`embed_dim` 128 and 256, from the same 2048-d teacher, and compares VeRi mAP / rank-1 and the cost (`python -m distill.compare`). Backbone widths are 128
(OSNet x0.25), 256 (OSNet x0.5), 512 (ResNet-18), 960 (MobileNetV3-Large), 1280 (EfficientNet-B0): `embed_dim` equal to the width adds no layer
(the "native" variants `osnet_x0_25_e128`, `osnet_x0_5_e256`), a different one adds one bias-free linear layer, which **is deployed** and counted in
`params deploy`.

**OSNet x0.25 is 128 wide, so only a 128-d embedding is meaningful there**: a 256-d embedding of a 128-d vector is a linear map of rank <= 128 (extra
dimensions carry no information). There is no `osnet_x0_25_e256` config, and `models.py` logs a WARNING whenever `embed_dim` is larger than the backbone width. The
128 vs 256 comparison should use `osnet_x0_5`, `resnet18`, `mobilenetv3` or `efficientnet_b0` (each has an `_e128` and an `_e256` config; for `osnet_x0_5`
the e256 one is the native width).

How distillation works across different dimensions (student 128 / 256, teacher 2048): the student and teacher features are never compared
directly.
- **embed**: `1 - cos(projector(f_s), f_t)`; the projector `Linear(D_s, 2048)` is training-only (not in `encode`, not in `params deploy`).
- **relation**: both batches are turned into N x N cosine-similarity matrices (diagonal dropped); these are compared row-wise (KL with temperature or
  MSE). The matrix size is the batch size, not the feature size, so the dimensions are irrelevant.
- **logit**: the student's own classifier (575 outputs) against the teacher logits (575): independent of D_s.
- **id / triplet**: hard labels on the student's logits / feature.
Tested explicitly with D_s = 128 / 256 against a 2048-d teacher (`distill/tests/test_embed_dim.py`).

Approximate sizes at 256x128 input (computed from the configs, no pretrained download):

| backbone | embed_dim | backbone width | params deploy | params total (with heads) |
|---|---|---|---|---|
| osnet_x0_25 | 128 only | 128 | 0.135 M | 0.47 M |
| osnet_x0_5 | 128 / 256 | 256 | 0.53 M / 0.50 M | 0.87 M / 1.17 M |
| mobilenetv3_large_100 | 128 / 256 | 960 | 4.33 M / 4.45 M | 4.66 M / 5.12 M |
| efficientnet_b0 | 128 / 256 | 1280 | 4.17 M / 4.34 M | 4.51 M / 5.01 M |
| resnet18 | 128 / 256 | 512 | 11.24 M / 11.31 M | 11.58 M / 11.98 M |

(ResNet-18 is above the 5M budget of PLAN.md 3.2; it is a reference point.)

## 3. Preprocessing path (identical in training, evaluation and the encoder)

1. Crop (BGR in the encoder, RGB file in training) -> PIL **bicubic stretch** resize to the teacher size 256x256 (`encoders.fastreid.to_batch`,
   `distill.data.build_transform`), float32 0..255, RGB.
2. Training only: flip, Pad(10) + RandomCrop, random erasing (FastReID's), applied once at 256x256; the teacher and the student see the same tensor.
3. `Student.encode`: `(x - mean) / std` (ImageNet), then `F.interpolate(bicubic, antialias)` to `student_input` (default 256x128; skipped when equal), backbone,
   GAP, embedding layer, BN neck. The teacher normalises inside its own model.

`distill.eval_veri`, the in-training evaluation and `encoders.student` all use steps 1 and 3, so a number from `eval_veri` is the number the encoder gives.
The PIL resize to 256x256 is never part of an exported ONNX graph; the resize to `student_input` is (`--input teacher`) or is the caller's job (`--input student`).

## 4. Config keys (`configs/distill/base.yaml`, every key has a default)

A config names `base: base.yaml` and overrides single keys (dicts merged, lists replaced). The experiment id is the file name without `.yaml`
(`osnet_x0_5_e128.yaml` -> `experiments/osnet_x0_5_e128/`). Unknown keys, wrong types and bad values stop the run with a message.
`--set a.b=value` overrides a key on the command line (the value is read as YAML; `1e-5` is a float; `null` is allowed where the table says so,
e.g. `--set output.log_md=null` to skip the LOG line). Env fallbacks: `VERI_ROOT`, `REID_WEIGHTS`, `REID_REPO`, `REID_DEVICE`.

| key | default | meaning |
|---|---|---|
| `id`, `device`, `seed`, `deterministic` | file name, cpu, 0, false | run id, `cpu` / `cuda` / `cuda:N`, seed, torch deterministic algorithms |
| `data.root` | env `VERI_ROOT` | VeRi-776 folder |
| `data.num_workers` | 4 | DataLoader workers |
| `data.label_order` | `string` | train class order: `string` (FastReID's `veri_<pid>` string sort) or `numeric` (int pid); must be the order of the teacher's classifier rows (section 6) |
| `data.label_map` | null | path of a `label_map.json` (section 6): labels = teacher rows, extra pids dropped; overrides `label_order` / `exclude_pids` |
| `data.exclude_pids` | `[]` | raw pids dropped from TRAIN before the relabel (section 6) |
| `data.aug.flip_prob / pad / erase_prob / color_jitter` | 0.5 / 10 / 0.5 / null | teacher-size augmentation, 0 = off |
| `teacher.weights`, `teacher.repo` | env `REID_WEIGHTS`, `REID_REPO` | teacher checkpoint and fast-reid clone |
| `teacher.sanity_images`, `teacher.sanity_min_acc` | 256, 0.5 | label-map guard: teacher top-1 on that many train images must reach the minimum, else abort (0 = skip) |
| `student.backbone`, `student.source` | osnet_x0_25, auto | torchreid `osnet_*`, timm name or torchvision name; `auto` = osnet -> torchreid else timm |
| `student.pretrained` | true | ImageNet weights (downloads: needs internet; without it the run stops with a message naming the two options below) |
| `student.pretrained_path` | null | local weights file for the backbone (a state dict, `osnet_x0_5_imagenet.pth`, ...), replaces `pretrained`; tensors matched by name and shape, < 50% matching is an error |
| `student.student_input` | [256, 128] | [H, W] the backbone sees |
| `student.embed_dim` | null | size of the deployed feature, 1..256; null = backbone width |
| `student.allow_large_embed` | false | lifts the 256 cap |
| `student.cls_scale` | 64 | 0 = linear classifier, s > 0 (int or float) = `s * cos(feat, W)` (like the teacher's logits) |
| `loss.weights` | embed 1, relation 1, logit 0.5, id 0.5, triplet 0.5 | per term, 0 = off |
| `loss.embed_kind`, `relation_kind` | cosine, kl | `cosine` / `l2`, `kl` / `mse` |
| `loss.relation_temp`, `logit_temp` | 0.1, 4.0 | temperatures |
| `loss.label_smoothing`, `loss.smoothing` | 0.1, fastreid | `fastreid`: eps/(C-1) on every non-target class (the teacher's training); `torch`: eps/C on all |
| `loss.triplet_margin / soft / norm` | 0.3 / false / true | batch-hard triplet on L2-normalised features |
| `train.p`, `train.k` | 16, 4 | identities per batch, images per identity |
| `train.epochs`, `train.batches_per_epoch` | 120, null | null = images // (p*k) |
| `train.optimizer`, `lr`, `momentum`, `nesterov`, `weight_decay` | sgd, 0.05, 0.9, true, 5e-4 | `sgd` / `adamw`; no weight decay on biases and BN |
| `train.warmup_epochs` (int or float), `warmup_start_factor`, `min_lr` | 5, 0.01, 1e-5 | linear warmup then cosine, per iteration |
| `train.grad_clip`, `amp`, `teacher_amp` | 0, true, false | AMP is used on cuda only |
| `eval.every`, `batch`, `workers`, `flip_test`, `teacher_reference` | 5, 128, 4, false, false | VeRi evaluation period (last epoch always), teacher evaluated once at start |
| `output.dir`, `log_md`, `tensorboard`, `overwrite` | experiments, experiments/LOG.md, false, false | artifact folder, log line, TensorBoard, replace an existing folder |

## 5. Losses (`distill/losses.py`)

`embed` 1 - cos(projector(f_s), f_t); `relation` row-wise KL(softmax(S_t / T) || softmax(S_s / T)) of batch cosine-similarity matrices (or MSE);
`logit` T^2 KL(softmax(t / T) || softmax(s / T)), teacher logits = 64 * cos(teacher feature, classifier rows) (the CircleSoftmax similarity without its training margin);
`id` label-smoothed cross entropy; `triplet` batch-hard on the P x K batch. All terms are computed in float32 (fp16 autocast cannot underflow the
distance clamp of the triplet loss). The default weights are **untuned starting points**.

## 6. Label alignment (do this first on the server)

The teacher's 575 classifier rows follow *some* order of the train identities, and the dataset labels must use the same one. There are **three label modes**:
`string` (default), `numeric` (`data.label_order`) and a **label map** (`data.label_map`, section below), which is what the released checkpoint needs: on the real
VeRi the diagnostic found every class recognised perfectly (purity 1.0) but its rows follow a *permuted* order that is neither string nor numeric. Two things can differ,
and the diagnostic finds both from the teacher itself:
- **Class order** (`data.label_order`): `string` (default) is what the pinned FastReID code does: pids renamed `veri_<pid>` and sorted as **strings**
  (`veri_10 < veri_100 < veri_2`). `numeric` sorts by the integer pid (2, 5, 7, 10, 33, 100), which an older FastReID with plain int pids would give. The two orders
  differ for almost every class, so a wrong choice gives a teacher top-1 at chance (about 1/575) and offsets scattered over hundreds of values.
- **A missing identity** (`data.exclude_pids`): the released teacher has 575 rows, the official VeRi-776 `image_train` has **576** identities (the authors' copy lacked
  one; 0389 was a guess, not confirmed). A pid is dropped from TRAIN before the relabel; with the right order a missing id is a constant shift after it.

`python -m distill.check_labels --data-root <VeRi> [--n 2000] [--dump table.json]` runs the teacher on about n train images and prints
1. the old summary (classes, offsets row - label, top-1 under the CURRENT `--label-order` / `--exclude-pids`);
2. per class (by pid) the teacher's modal argmax row and its purity: mean purity, classes with purity >= 0.5, distinct modal rows, whether the map is injective, the first 10 `(pid, row, purity)`;
3. the best 3 hypotheses "rows follow ORDER with pid p missing" (order in string / numeric, p = every train pid or none), each scored by the classes whose modal row equals the
   expected row (rank of the pid among the kept pids) and by image top-1. If the best explains >= 90% of the classes it prints the flags to use, e.g.
   `--set data.label_order=numeric --set 'data.exclude_pids=[389]'`, and the confirmation command `--label-order numeric --exclude-pids 389` (accuracy ~1.0, exit 0);
   between 50% and 90% it prints the best flags as a partial match (several ids missing?); below 50% it says the teacher classifier does not match these identities at all
   (the classifier may be unusable).

If nothing matches: check the features with `python -m distill.eval_veri --model teacher --data-root <VeRi>` (retrieval mAP / rank-1 are independent of the classifier rows),
and train without the teacher classifier: `--set loss.weights.logit=0 --set teacher.sanity_min_acc=0`. The embedding and relation distillation and the hard-label
ID / triplet losses (on our own labels and our own student classifier) do not use the teacher's classifier; only the logit term and the sanity guard do.
**Label map (permuted rows).** When no string / numeric hypothesis reaches 50% but the mean purity is >= 0.9, the classifier is usable and the pid -> row map is read straight
from the teacher: `python -m distill.check_labels --data-root <VeRi> --device cuda --n 6000 --write-map experiments/label_map.json`. Each pid gets its modal row. With 576 pids and 575
rows exactly one row is shared by two pids: the pid with the higher mean teacher logit at that row is kept, the other is the EXTRA pid (not in the teacher's training set); both are
printed with the margin; a margin below 1.0 logit prints a WARNING (the two pids look the same to the teacher) with the recipe `--force-extra-pid <pid>`, which makes that
colliding pid the extra one instead. Nothing is guessed otherwise (mean purity < 0.9, more than one collision, unmapped rows: no map is written, exit 1, all collisions listed). The file
`label_map.json` holds `pid_to_row`, `excluded_pids`, `n_rows` (575), `n` (images used), `mean_purity` and `teacher_weights_sha256`. Confirm it with
`python -m distill.check_labels --data-root <VeRi> --device cuda --label-map experiments/label_map.json` (accuracy ~1.0, exit 0; it prints `label map confirmed: accuracy ..., N classes, injective` and skips the order hypotheses); `python -m distill.check_data --label-map ...` previews
it. Train with `--set data.label_map=experiments/label_map.json`: the labels ARE the teacher rows (0..574, `num_classes` 575), the extra pid's images are dropped from TRAIN only
(they stay out of the sampler and the ID loss), `label_order` / `exclude_pids` are ignored, and the run stops with a clear message if the map's rows differ from the teacher's or a
train pid is neither mapped nor excluded (a map made for another copy). `metrics.json` records the map path, its sha256, the excluded pids and the number of dropped images.
Server sequence:
```bash
python -m distill.check_labels --data-root $VERI_ROOT --device cuda --n 6000 --write-map experiments/label_map.json
python -m distill.check_labels --data-root $VERI_ROOT --device cuda --n 6000 --label-map experiments/label_map.json     # accuracy ~1.0
bash scripts/train_distill.sh configs/distill/osnet_x0_5_e128.yaml --set data.label_map=experiments/label_map.json
```
`--dump` writes the full per-class table. `train.py` stops on a class-count mismatch (both counts, the shell id count, the `exclude_pids` / `label_order` hint) and keeps the
teacher top-1 guard (`teacher.sanity_min_acc`). `check_data --label-order` previews the relabel.

### Step 0: `python -m distill.check_data`

Run it first. It lists the three folders, parses every file name, compares the counts with the official VeRi-776, checks the query / gallery protocol and decodes
`--n-decode` (default 200) random images per split through the real dataset with the eval and the train transform. What the numbers should look like on a good copy:

| | images | ids | notes |
|---|---|---|---|
| `image_train` | 37,778 | 576 | about 66 images per id, 20 cameras; the teacher expects **575** labels: a WARNING until `data.exclude_pids` is set (section 6) |
| `image_query` | 1,678 | 200 | ids not in the train ids |
| `image_test` | 11,579 | 200 | the gallery; ids not in the train ids |

Every query image needs a gallery image of the same id from another camera (the protocol drops same-id-same-camera entries): 0 queries without a valid match is expected,
otherwise the run ends with an ERROR and lists them. The first / last 5 `pid -> label` pairs must show FastReID's **string** order (`1 -> 0, 10 -> 1, 100 -> 2, ...`).
Exit code 1 on ERRORS (missing folder, no image, file names that do not match `<pid>_c<cam>...jpg`, unreadable or corrupt images, a query without a valid match);
count differences, overlapping ids and duplicate file names are WARNINGS only (the 1678 query images that are also in `image_test` are expected: VeRi-776's query set is a subset of the test set, the evaluation drops the query itself). `--out` also writes `samples_train.jpg` (4 ids x 4 augmented images, one id per row: the
captions `pid / label / cam` must agree within a row), `samples_eval.jpg` (a query followed by 3 valid gallery matches: same vehicle, other camera), `report.md` and
`check_data.json`. `--exclude-pids 389` shows the label count after dropping a pid.

## 7. Artifacts

`experiments/<id>/`: `config.yaml` (resolved), `log.jsonl` (one json per epoch), `best.pth` (best VeRi mAP; the last epoch when eval is off), `last.pth`
(+ optimizer and scaler, for `--resume`), `metrics.json` (id, student config, `embed_dim`, `feat_dim`, params total / deploy, input size, best result,
teacher reference), `tb/` (optional). One line per finished run is appended to `experiments/LOG.md`. An existing non-empty `experiments/<id>` is refused
unless `--resume` or `output.overwrite=true` (with `overwrite`, the old artifacts are removed only after the label-count and teacher-sanity checks passed).
`--resume` continues at the exact epoch and learning rate (the LR is a function of the iteration) and restores the teacher reference result; it refuses a config
whose `data`, `student`, `loss` or `train` section differs from the run's `config.yaml` (it lists the keys; `data.num_workers` is ignored) unless
`--force-resume`, in which case the new config is saved as `config.resume_<n>.yaml` and `config.yaml` stays as it was. The
checkpoint holds `student_config` (with `embed_dim`; older checkpoints without it still load), `state_dict`, `epoch`, `metrics`, plain Python types only.

## 8. Server commands

```bash
source venv310/bin/activate                      # CUDA environment, requirements-models-cuda.txt
export VERI_ROOT=/data/VeRi                      # image_train / image_query / image_test
bash scripts/download_fastreid_veri.sh           # teacher checkpoint + fast-reid clone (if not yet there)
# the teacher tools (check_labels, eval_veri --model teacher) read these; train_distill.sh sets them itself
export REID_WEIGHTS=$PWD/models/veri_sbs_R50-ibn.pth REID_REPO=$PWD/external/fast-reid REID_DEVICE=cuda

# 0. does the dataset load? (no teacher, no GPU needed; --out writes sample grids and a report)
python -m distill.check_data --data-root $VERI_ROOT --out experiments/check_data

# 1. label alignment (section 6); put the pid it prints into data.exclude_pids of the configs (or --set data.exclude_pids=[389])
python -m distill.check_labels --data-root $VERI_ROOT --device cuda

# 2. teacher reference on VeRi: should reproduce the FastReID zoo numbers; it is the 2048-d row of the table
python -m distill.eval_veri --model teacher --data-root $VERI_ROOT --device cuda --out experiments/teacher_reference.json

# 3. train the 128-d and 256-d students (one folder each)
bash scripts/train_distill.sh configs/distill/osnet_x0_5_e128.yaml
bash scripts/train_distill.sh configs/distill/osnet_x0_5_e256.yaml
#    the other families: resnet18_e128/_e256, mobilenetv3_e128/_e256, efficientnet_b0_e128/_e256, osnet_x0_25_e128 (x0.25 is only 128 wide)
#    quick smoke run: --set id=smoke --set train.epochs=2 --set train.warmup_epochs=0 --set train.batches_per_epoch=20 --set eval.every=1 --set output.log_md=null (warmup_epochs must be smaller than epochs) ; resume: add --resume

# 4. evaluation (also done inside training) and the comparison table
python -m distill.eval_veri --model student --checkpoint experiments/osnet_x0_5_e128/best.pth --data-root $VERI_ROOT --device cuda --flip-test
python -m distill.compare --experiments experiments --md experiments/compare.md

# 5. the student in the full evaluation (problem_extractor) -- see .claude/skills/full-eval-run
REID_WEIGHTS=$PWD/experiments/osnet_x0_5_e128/best.pth REID_DEVICE=cuda \
  python -m problem_extractor.full_eval --config <yaml> --encoder encoders.student:encode --model-name osnet_x0_5_e128 \
  --work <work> --device cuda --batch 64
```
`python -m distill.export experiments/<id>/best.pth [--onnx out.onnx]` prints config, size and feature dimension and optionally writes an ONNX graph of `Student.encode`.

**Server without internet.** The ImageNet weights of the students are downloaded (OSNet: Google Drive via torchreid; timm / torchvision: their hubs). Without internet the run
stops with "could not get the ImageNet weights ... no internet". Two ways out: `--set student.pretrained=false` (random initialisation; fine for a first test, expect a worse
student), or download the file on a machine with internet and copy it over: for OSNet the file `osnet_x0_5_imagenet.pth` (URLs in `torchreid/reid/models/osnet.py`, `pretrained_urls`,
and in the error message), then `--set student.pretrained_path=/path/osnet_x0_5_imagenet.pth` (the same works for timm / torchvision state dicts). The path can also go into the config.

## 9. Smoke test of the real CLI with the real teacher (CPU, no VeRi)

A fake tree with exactly 575 train identities (the teacher's class count) lets `distill.train` run end to end with the real teacher checkpoint. The
label-count check is **not** bypassed; only the teacher accuracy guard is switched off, because random images are not recognised by the teacher:

```bash
.venv-models/bin/python -m distill.tests.helpers --fake-veri /tmp/fake_veri --pids 575 --per-cam 1
VERI_ROOT=/tmp/fake_veri PY=.venv-models/bin/python bash scripts/train_distill.sh configs/distill/osnet_x0_5_e128.yaml \
  --set student.pretrained=false --set student.student_input=[64,32] --set train.epochs=1 --set train.warmup_epochs=0 \
  --set train.batches_per_epoch=2 --set train.p=4 --set train.k=2 --set teacher.sanity_min_acc=0 --set eval.every=1 \
  --set eval.workers=0 --set data.num_workers=0 --set output.dir=/tmp/fake_exp --set output.log_md=null
```
About 10 s on CPU. Without `--pids` the tree has the 6 identities of the unit tests and the count check stops the run.

## 10. What is verified where

Verified here (CPU, `.venv-models`): the unit tests of `distill/tests` (data parsing and relabel, P x K sampler, every loss incl. hand-computed values and fp16 / bf16
inputs, student shapes for embed_dim 128 / 256, config validation, a 2-epoch smoke train with a stub teacher on a synthetic VeRi tree for OSNet and ResNet-18,
resume, sanity guard, two students with different embed_dim side by side, `distill.compare`, checkpoint -> `encoders.student`), one batch with the real
teacher checkpoint (575 classes) and the teacher wrapper against `build_reference`.

The unattended sweep (section 11) is verified with a fake `nvidia-smi`, a fake train command and one real 2-run end-to-end on CPU; its GPU pool, OOM handling and the `full_eval` hand-over have never run on the server.

Only on the server: real VeRi-776 numbers (teacher reference, student mAP), the 575 / 576 identity question, GPU speed and AMP, ImageNet-pretrained downloads,
ONNX export (the `onnx` package is not installed here: the export is untested), and everything about the quality of the default loss weights, learning rates and
schedule, which are **untuned**.

## 11. Unattended sweep (`distill/sweep.py`, `configs/distill/sweep.yaml`, `scripts/run_sweep.sh`)

**Status: written and tested on CPU only (fake `nvidia-smi`, fake train command, and one real 2-run end-to-end with the stub teacher on a fake VeRi tree). Nothing here has run on the
real server, with real VeRi, a real GPU or the real teacher.**

One command trains a whole list of configs on a GPU pool, writes `experiments/compare.md` and evaluates the best runs on the problem pipeline:
```bash
export VERI_ROOT=/data/VeRi
python -m distill.check_labels --data-root $VERI_ROOT --device cuda --n 6000 --write-map experiments/label_map.json     # once (section 6)
bash scripts/run_sweep.sh --dry-run                                  # the plan: 19 runs, their overrides, weights found, existing state; runs nothing
nohup bash scripts/run_sweep.sh --gpus 2 3 --max-hours 60 --top 3 \
    --full-eval-config /home/Raid/Data/fe_config.yaml --work /home/Raid/Data/fe_work > logs/sweep_main.out 2>&1 &     # or in tmux
```
Every run is `python -m distill.train --config configs/distill/<base>.yaml --set id=<id> --set data.label_map=<map> --set train.epochs=N
--set train.warmup_epochs=min(5, N // 10) [--set student.pretrained_path=<file> | --set student.pretrained=false] <the run's overrides> --device cuda`
with `CUDA_VISIBLE_DEVICES=<gpu>`; there is no yaml per run, `sweep.yaml` holds `id`, `stage`, `base` and `set:` only. **`--epochs` defaults to 60** (the two manual
runs of the instructions use 120; a manual 120-epoch run is only comparable to the sweep runs at equal epochs, and a stage-A run that the sweep itself has to start trains 60).

### What the stages test (queue order = stage order, so if time runs out the most important ones are done)

| stage | runs | question |
|---|---|---|
| **A** main comparison | `osnet_x0_5` / `resnet18` / `mobilenetv3` / `efficientnet_b0` at embed 128 and 256, plus `osnet_x0_25_e128` (ids = config names) | which backbone family and size, and does 256-d beat 128-d? |
| **B** loss ablations (`osnet_x0_5_e128__<tag>`) | `hard_only` (embed = relation = logit = 0, id = triplet = 1.0: **no distillation, the baseline**), `distill_only` (id = triplet = 0), `no_logit`, `no_relation`, `no_embed`, `all_x2` (embed = relation = 2) | does distillation help at all (compare with `hard_only`), which distillation term matters, are the untuned weights too small? |
| **C** input size (`osnet_x0_5_e128__in256x256`, `__in128x64`) | `student.student_input` [256, 256] and [128, 64] (default [256, 128]) | accuracy against cost of the input resolution |
| **D** init and size | `osnet_x0_5_e128__scratch` (no ImageNet weights), `osnet_x0_5_e64` (embed_dim 64) | benefit of the ImageNet initialisation, and a small-size data point |

`hard_only` uses the FastReID weights 1 / 1 for id / triplet (the base config has 0.5 / 0.5 next to the distillation terms), so it is a properly scaled stand-alone hard-label
training. The teacher still runs in that run (its features are unused). Everything not listed is the base config; the B / C / D runs are compared with `osnet_x0_5_e128` of stage A.

**Pretrained weights are offline.** For every run the sweep looks for `models/pretrained/<backbone>.pth`, then `models/<backbone>_imagenet.pth` (`<backbone>` = `student.backbone`:
`osnet_x0_5`, `resnet18`, `mobilenetv3_large_100`, `efficientnet_b0`, `osnet_x0_25`) and passes the absolute path as `student.pretrained_path` (which replaces `student.pretrained`: no
download is attempted). Without a file the run gets `student.pretrained=false` (random init) and `init: scratch (no weights file)` in the status, so a missing file never kills a run
(but note that those runs are then not comparable with the ImageNet ones: put the files there first; `--dry-run` shows the `init` of every run). `scratch` never uses weights.

### Cost

`runs x epochs x epoch time / number of GPUs`. The epoch time on the server is unknown. Take the epoch time of the first manual run (`log.jsonl`, `train_seconds` + the evaluation every
5 epochs) and multiply: 19 runs x 60 epochs = 1140 epochs (the bigger students and the 256x256 input are slower than OSNet x0.5; a 5 s difference per epoch adds up to 1.5 h). `--dry-run`
prints the numbers to multiply. Use `--max-hours H` to bound the time (no new run is started after H hours; the running ones finish), and `--stages A B` or `--only <id> ...` to run a part.

### Behaviour while unattended

- **GPU pool**: one run per GPU; `--gpus 2 3` (default: all that `nvidia-smi` reports, else 0). A run starts when the GPU has `--min-free-mib` (12000) free, polled every minute; after 6 h
  of waiting the run is `skipped: gpu busy` and the GPU takes the next one. `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so the ids are `nvidia-smi`'s.
- **Never twice**: a finished run (`experiments/<id>/metrics.json`) is skipped; a run with the lock `experiments/<id>/.running` (pid + host; stale when the pid is dead, a lock of another host is
  trusted) or a `distill.train` process of that id (`--set id=<id>`, else the stem of `--config`; this is how your manual `osnet_x0_5_e128` / `_e256` are recognised) is
  `running elsewhere: skipped`. A run with `last.pth` and no `metrics.json` is **resumed** (`--resume`, never `--force-resume`: a changed config makes the run fail with the list of differing
  keys; this happens when the same run was started by hand with other settings, e.g. 120 epochs: resume that one by hand). A folder without `last.pth` (crash in epoch 1) is restarted
  (`output.overwrite=true`, which only removes the run's own artifacts).
- **Failures**: one automatic retry (resume) after a failure, then `failed` (see the note column and `logs/sweep/<id>.log`), the sweep goes on. An OOM in the log (`failed: oom`) requeues the
  run once at the END of the queue (the other runs may free memory), a second OOM is final.
- **Stop**: `kill <pid>` or Ctrl-C (SIGTERM / SIGINT): nothing new is launched, the children get SIGTERM (SIGKILL after 30 s), the sweep removes its lock files, writes the status and exits 130.
  Checkpoints are written every epoch, so nothing is lost beyond the current epoch. `kill -9` leaves stale locks (cleaned by the next start) and orphaned children (caught by the process check).
- **Resume after a reboot or a stop**: run the same command again. Finished runs are skipped, interrupted ones resume, `full_eval` is resumable (a finished step says so).
- Per-run logs `logs/sweep/<id>.log` (every attempt appended with its command line), `logs/sweep/full_eval_<id>.log`.

### Reading `experiments/sweep_status.md`

Rewritten atomically after every state change and every 30 s (so `epoch` and `best mAP` of running runs are fresh). The top shows the exact command to rerun, GPUs, epochs, limits and a summary.
One row per run: `id`, `stage` (E = full evaluation), `status` (`queued`, `waiting for gpu`, `running`, `retrying`, `done`, `failed`, `failed: oom`, `skipped: gpu busy`,
`running elsewhere: skipped`, `not started (max-hours)`, `interrupted`, `not started (interrupted)`), `gpu`, `epoch` (last epoch in `log.jsonl` / planned), best VeRi mAP and rank-1 so far (percent, evaluated every 5 epochs),
`init` (`imagenet (<file>)`, `scratch`, `scratch (no weights file)`), start time, seconds (this sweep) and a note (the last output line of a failure, `resumed from epoch k`, the OOM requeue).

### After the training

`experiments/compare.md` (`python -m distill.compare`: every `experiments/*/metrics.json` plus the teacher row). With `--top N --full-eval-config <yaml> --work <dir>` the N plan runs with the best VeRi mAP
(`distill.compare.rank`; `python -m distill.compare --top N --ids ...` prints the same selection) go one after the other, on the first GPU, through
`python -m problem_extractor.full_eval --config <yaml> --encoder encoders.student:encode --model-name <id> --work <dir> --device cuda --batch 64 --temporal-problems-only --recovery-direction both`
with `REID_WEIGHTS=experiments/<id>/best.pth REID_DEVICE=cuda`. A failing evaluation is `failed` in the table and the next one still runs. The full evaluations are not limited by `--max-hours`.
Exit code: 0 all fine, 1 at least one run or evaluation failed, 130 stopped.

Tests: `distill/tests/test_sweep.py` (plan, dry run, skip / lock / resume decisions, status file, GPU gate with a fake `nvidia-smi`, retry / OOM requeue / max-hours with `distill/tests/fake_cmd.py`,
SIGTERM, top-N, and two real `distill.train` runs through `distill/tests/stub_train.py`).
