---
name: distill-train
description: Train and compare distilled student re-ID models (128-d / 256-d embedding) from the FastReID VeRi teacher: label check, teacher reference, training, evaluation, comparison table, use as an encoder. Use when asked to distill, train a student, run distill.train, compare embedding sizes, or use encoders.student.
---

# Distillation: train and compare students

Run from the repo root on the GPU server. Design, config keys, losses and what is verified: `docs/DISTILLATION.md`.

```bash
source venv310/bin/activate
export VERI_ROOT=/data/VeRi                        # image_train / image_query / image_test
bash scripts/download_fastreid_veri.sh             # teacher checkpoint + fast-reid clone, if missing
# read by the teacher tools below (check_labels, eval_veri --model teacher); train_distill.sh sets them itself
export REID_WEIGHTS=$PWD/models/veri_sbs_R50-ibn.pth REID_REPO=$PWD/external/fast-reid REID_DEVICE=cuda
```

## 0. Data check (first, once per VeRi copy; no teacher or GPU needed)

```bash
python -m distill.check_data --data-root $VERI_ROOT --out experiments/check_data      # [--n-decode 200] [--exclude-pids <pid>]
```
Expect train 37,778 images / 576 ids, query 1,678 / 200, test 11,579 / 200, 0 queries without a valid gallery match, 0 decode failures; look at
`samples_train.jpg` (one identity per row) and `samples_eval.jpg` (a query and its matches). Exit code 1 = a real problem (ERROR lines); count differences are only
WARNINGS (the 576 vs 575 ids one is handled in step 1).

## 1. Label check (once per VeRi copy)

```bash
python -m distill.check_labels --data-root $VERI_ROOT --device cuda
```
The teacher has 575 classifier rows, the official VeRi-776 train has 576 ids, and the rows may follow another class ORDER than FastReID's pinned string order
(`veri_10 < veri_100 < veri_2`): the numeric pid order is the usual alternative. The tool takes the teacher's modal argmax row per class and tests "order string / numeric, pid p
missing" for every p. If the best hypothesis explains >= 90% of the classes it prints the flags, e.g. `--set data.label_order=numeric --set 'data.exclude_pids=[389]'` (add them
to the configs or pass them to `train_distill.sh`) and the confirmation `--label-order numeric --exclude-pids 389`: accuracy ~1.0, exit 0. If it says the classifier does not
match these identities at all, check the features with `python -m distill.eval_veri --model teacher ...` and train with `--set loss.weights.logit=0 --set teacher.sanity_min_acc=0`
(only the logit term and the guard use the teacher classifier). `--dump table.json` writes the per-class table.

**Permuted rows (what the released checkpoint needs).** If no order matches but every class is recognised (mean purity ~1.0), the message says the classifier is usable with a permuted
order. Build the exact map from the teacher (the single pid that shares a row with another is the extra one, resolved by the mean logit; more collisions are not guessed), confirm it, and pass it
to every training run:
```bash
python -m distill.check_labels --data-root $VERI_ROOT --device cuda --n 6000 --write-map experiments/label_map.json
python -m distill.check_labels --data-root $VERI_ROOT --device cuda --n 6000 --label-map experiments/label_map.json      # accuracy ~1.0, exit 0
bash scripts/train_distill.sh configs/distill/osnet_x0_5_e128.yaml --set data.label_map=experiments/label_map.json
```
A margin < 1.0 at the collision prints a WARNING; add `--force-extra-pid <pid>` to `--write-map` to make the other colliding pid the extra one. Label modes: `data.label_order` string (default) / numeric, or `data.label_map` (overrides both and `data.exclude_pids`). `distill.train` aborts with a clear message on a class-count
mismatch and on a failed teacher top-1 guard. Details: `docs/DISTILLATION.md` section 6.

## 2. Teacher reference (the 2048-d row of the table)

```bash
python -m distill.eval_veri --model teacher --data-root $VERI_ROOT --device cuda --out experiments/teacher_reference.json
```
Expect roughly the FastReID zoo numbers for SBS R50-ibn on VeRi-776 (compare with `docs/ENCODERS.md`); far lower means a data / checkpoint problem.

## 3. Train the students

```bash
bash scripts/train_distill.sh configs/distill/osnet_x0_5_e128.yaml       # id = file name -> experiments/osnet_x0_5_e128/
bash scripts/train_distill.sh configs/distill/osnet_x0_5_e256.yaml
bash scripts/train_distill.sh configs/distill/osnet_x0_5_e128.yaml --resume          # continue after an interruption
bash scripts/train_distill.sh configs/distill/resnet18_e128.yaml --set id=smoke --set train.epochs=2 --set train.warmup_epochs=0 --set train.batches_per_epoch=20 --set eval.every=1 --set output.log_md=null --device cuda   # quick test (warmup must be < epochs)
```
Configs: `{osnet_x0_5,resnet18,mobilenetv3,efficientnet_b0}_e128/_e256` and `osnet_x0_25_e128` (x0.25 is only 128 wide: a 256-d embedding would be rank-deficient, so there
is no e256 for it; compare 128 vs 256 on the other families). `student.embed_dim` is the size of the deployed feature (1..256; more needs
`student.allow_large_embed: true`). An existing `experiments/<id>` is refused: use `--resume` (refused again if data / student / loss / train differ from the saved `config.yaml`: restore them or add
`--force-resume`), another id or `--set output.overwrite=true`. Weights, lr and
schedule in `configs/distill/base.yaml` are untuned: watch the first epochs (`log.jsonl`, `--set output.tensorboard=true`) before launching all variants.

No internet on the server: the ImageNet weights of the student cannot be downloaded (the run stops with a message). Use `--set student.pretrained=false` (random init) or copy the
weights file over and pass `--set student.pretrained_path=/path/osnet_x0_5_imagenet.pth` (OSNet files: the URLs in the error message / `torchreid.models.osnet.pretrained_urls`).

## 4. Evaluate and compare

```bash
python -m distill.eval_veri --model student --checkpoint experiments/osnet_x0_5_e128/best.pth --data-root $VERI_ROOT --device cuda [--flip-test]
python -m distill.compare --experiments experiments --md experiments/compare.md
```
The table has one row per `experiments/*/metrics.json` (student, embed_dim, input, params total / deploy, mAP, rank-1/5/10) and the teacher row when
`experiments/teacher_reference.json` exists. Each finished run also appends a line to `experiments/LOG.md`.

## 5. Use a student as an encoder

```bash
REID_WEIGHTS=$PWD/experiments/osnet_x0_5_e128/best.pth REID_DEVICE=cuda python -m problem_extractor.full_eval --config <yaml> \
  --encoder encoders.student:encode --model-name osnet_x0_5_e128 --work <work> --device cuda --batch 64
```
(`full-eval-run` for the rest.) The embedding dimension (128 / 256) is read from the checkpoint; no `REID_REPO` is needed. `python -m distill.export <ckpt>` prints the
config, parameter counts and feature size.

## 6. Unattended sweep (many runs, GPU pool, vacation mode)

```bash
bash scripts/run_sweep.sh --dry-run                                   # plan: runs per stage (stage O = the OSNet grid: O1 width x embed + seed repeats, O2 losses incl. hard_only, O3 input, O4 optimisation, O5 data/init; then A = other families), total epochs, MISSING weight files
bash scripts/run_sweep.sh --preflight-only --gpus 2 3                 # tiny real run of EVERY config + time estimate per run / stage: experiments/sweep/preflight.md; choose --max-hours from it
nohup bash scripts/run_sweep.sh --gpus 2 3 --top 3 --full-eval-config <fe_config.yaml> --work <fe_work> > logs/sweep_main.out 2>&1 &
cat experiments/sweep/sweep_status.md                                 # live table; launch command + preflight summary at its top
python -m distill.compare_osnet --plots                               # experiments/sweep/osnet_report.md: ranking, per-axis deltas, what matters (noise threshold), Pareto, missing runs
```
Everything of the sweep lives in **`experiments/sweep/`** (manual runs in `experiments/` never mix in; `teacher_reference.json` / `label_map.json` are linked there). **The first thing the sweep does is the preflight**
(a 4-batch training + subset VeRi evaluation of every run to be started, in parallel over the GPUs; it does not exercise `--resume`): a failing run is `preflight failed: <reason>` and skipped, all failing = stop,
`--preflight-strict` = any failure stops, `--no-preflight` skips it (use on a rerun). It prints the estimated hours per run, per stage (cumulative) and in total, and which stages fit into `--max-hours` (no default, none recommended).
Needs `experiments/label_map.json` (step 1) and the ImageNet weights as `models/pretrained/<backbone>.pth` or `models/<backbone>_imagenet.pth`: **a run without its weights file is SKIPPED** (listed loudly with the torchreid
download link); `--allow-scratch` trains it from random weights instead. 60 epochs per run by default (`--epochs`; `epochs30` / `epochs120` are fixed). Select with `--stages O3 A` (prefix `O` = O1..O5), `--only`, `--max-runs N`;
`--seed S` repeats runs with another seed (measures the noise). Finished runs are skipped (also when the process crashed after writing `metrics.json`), runs of another process too (`running elsewhere`), interrupted ones resume: after a
reboot or `kill` run the SAME command again. A GPU must have `--min-free-mib` (auto = 1.3 x preflight peak + 1024) free before it takes a run (no run is lost to a busy GPU; `--gpu-wait-hours H` exits with code 3 when all stay busy).
One retry after a failure, OOM requeues once at the end, 3 identical non-OOM failures in 10 min pause the queue 30 min, one sweep per folder (`sweep.lock`). `--max-hours` stops launching. At the end the sweep writes
`experiments/sweep/compare.md`, `experiments/sweep/osnet_report.md` (runs with other epochs / scratch init are listed apart, without deltas) and, with `--top N`, runs `full_eval` of the N best (by VeRi mAP) on the free GPU.
Details and what each stage tests: `docs/DISTILLATION.md` section 11 (CPU-tested only).

## Tests (no GPU, no VeRi)

```bash
.venv-models/bin/python -m unittest discover -s distill/tests -t .
.venv-models/bin/python -m unittest encoders.tests.test_encoders
```
