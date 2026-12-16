---
name: run-vehicle-reid-study
description: Run, test, check, and drive the vehicle re-ID study pipelines (eval kit, zero-shot encoders, dataset generator, problem extractor). Use when asked to run, test, check, start, build, or verify the study, the eval kit, the selftest, the zero-shot encoders, or the TransReID/CLIP-ReID/OSNet checkpoints.
---

# Vehicle re-ID study: run and drive

Study folder, no GUI and no server. Five CLI pipelines share one repo:
`reid_eval_kit/` (evaluation kit), `encoders/` (TransReID, CLIP-ReID, OSNet embeddings),
`scripts/run_zero_shot.sh` (encoders -> templates -> evaluation), `dataset_generator/`, and
`problem_extractor/`. Real data is not on this machine (`data/` is empty), so the agent path
runs on **synthetic data** built by the eval kit.

Paths are relative to the study root `/home/raidcsal/workspace/vehicle-reid-study/`.

## Agent path: the driver

`.claude/skills/run-vehicle-reid-study/driver.sh` is the harness. Run it from anywhere:

```bash
bash .claude/skills/run-vehicle-reid-study/driver.sh check          # 4 unit-test suites, about 15 s
bash .claude/skills/run-vehicle-reid-study/driver.sh encoder-load   # each encoder with its real checkpoint
bash .claude/skills/run-vehicle-reid-study/driver.sh make-data      # synthetic dataset + split in /tmp/study_smoke
bash .claude/skills/run-vehicle-reid-study/driver.sh zero-shot      # make-data, then scripts/run_zero_shot.sh
bash .claude/skills/run-vehicle-reid-study/driver.sh selftest       # kit selftest, several minutes
```

Environment: `WORK` (scratch, default `/tmp/study_smoke`), `MODELS` (default `transreid`),
`DEVICE` (`cpu` or `cuda`). Keep scratch outside the repo.

Results so far on this machine (no GPU, 14 CPUs, 15 GB RAM):

| command | result |
|---|---|
| `check` | passes (14 + 60 + 15 + 12 tests) |
| `selftest` | passes, ends with `SELFTEST OK` and writes report files under `WORK/selftest/` |
| `make-data` | passes |
| `encoder-load` | **fails** for transreid and clipreid; osnet has no checkpoint (see Gotchas) |
| `zero-shot` | **fails** at the transreid load step (same cause), so no templates or report are written |

Look at outputs: the eval kit writes PNG figures and `report.md` files. Open a figure with the
Read tool to check it rendered (`roc_global.png` from the selftest rendered as a real ROC plot).
There is no screenshot step because there is no GUI.

## Setup

Two venvs, both already present here (Python 3.12.3). The study venv `.venv` is built from
`requirements.txt`; the model venv `.venv-models` from `requirements-models.txt` (torch 2.9.1 CPU,
`timm`, `yacs`, `torchreid`). The driver calls both directly. Check the model venv:

```bash
cd /home/raidcsal/workspace/vehicle-reid-study && .venv-models/bin/python -c "import torch,torchvision,timm,yacs,torchreid;print('models venv ok')"
```

The official repositories are local clones in `external/` (git-ignored): TransReID at `dec5504`.
The clone needs one patch, applied here with the command below.

```bash
sed -i 's/^from torch\._six import container_abcs$/import collections.abc as container_abcs/' \
  external/TransReID/model/backbones/vit_pytorch.py
```

## Gotchas

- **Official TransReID does not import on torch 2.x.** `model/backbones/vit_pytorch.py` imports
  `torch._six`, which was removed. The `sed` above is the fix (already applied in this clone). It
  must be reapplied if `external/TransReID` is re-cloned.
- **TransReID checkpoint is 256x256, the encoder uses 256x128.** `models/transreid_veri_vit.pth`
  has `base.pos_embed` of shape `[1, 442, 768]`, which is 21x21 patches + cls, the official
  `configs/VeRi/vit_transreid_stride.yml` at `SIZE 256x256`, `STRIDE 12`. `encoders/transreid.py`
  forces `INPUT.SIZE_TEST=[256,128]` (211 tokens), so loading fails with a size mismatch.
- **TransReID checkpoint has SIE keys, the encoder builds with SIE off.** `base.sie_embed`
  `[160,1,768]` is unexpected under `strict=True`. Both issues need a decision: input size and
  whether to feed camera/view labels (the SIE path). Not changed here, because it alters the
  study's input spec (`docs/ENCODERS.md` open questions 3 and 5).
- **CLIP-ReID has no VeRi config selected.** `encoders/clipreid.py` raises until `OFFICIAL_CONFIG`
  is set. The checkpoint `models/clipreid_veri_vit.pth` is present (315 keys, classifier 576 classes).
- **OSNet has no vehicle checkpoint.** `REID_WEIGHTS` must point to a file; none is chosen.
  `torchreid` is installed in `.venv-models`.
- **`make_split` needs at least 20 crops per video and a site-disjoint test set.** A 12-video
  synthetic set with 3 sites fails with `the split has no videos`. The driver uses 24 videos,
  4 sites, `--n-val 6 --n-test 14`.
- **`make_split.py` must run from `reid_eval_kit/`** (it imports `reid_data`). `run_zero_shot.sh`
  does this itself; a hand-run needs `cd reid_eval_kit`.
- **`selftest` prints many `WARNING: only 7996 validation negatives for FAR target 0.001` lines.**
  Expected on the synthetic set, not a failure.
- **`dataset_generator` and `problem_extractor` need real inputs.** `configs/dataset_generator.yaml`
  points at `/path/to/dataset_server/root` (a placeholder). Their only check here is `check`
  (unit tests). `dry_run` needs the dataset server mount.

## Troubleshooting

| symptom | fix |
|---|---|
| `ModuleNotFoundError: No module named 'torch._six'` | apply the `sed` in Setup |
| `size mismatch for base.pos_embed` (442 vs 211) | input-size decision open; see Gotchas |
| `Unexpected key(s) in state_dict: "base.sie_embed"` | SIE decision open; see Gotchas |
| `clipreid: no config is selected yet` | set `OFFICIAL_CONFIG` in `encoders/clipreid.py` after choosing the VeRi config |
| `the split has no videos` | enlarge the synthetic dataset (see Gotchas); the driver's values work |
