# Encoders for the evaluation kit

Five encoders (osnet, transreid, clipreid, fastreid, student) produce the embeddings that `reid_eval_kit/export_templates.py` reads (see `reid_eval_kit/TEMPLATE_FORMAT.md`).
Code: `encoders/osnet.py`, `encoders/transreid.py`, `encoders/clipreid.py`, `encoders/fastreid.py`, `encoders/student.py`, shared helpers in `encoders/common.py`.
Each one is used through `--encoder encoders.<name>:encode`, with the study folder on `PYTHONPATH`.

Common to osnet, transreid and clipreid (fastreid has its own preprocessing, see its section): input 256x128 (H x W), RGB, PIL bicubic resize (aspect ratio not kept), the crop is already cut by the exporter
(`letterbox` or `unpad_stretch`). The output is the raw feature (no L2 normalisation; the evaluation normalises).

## Environment variables

| variable | used by | meaning |
|---|---|---|
| `REID_WEIGHTS` | all | path to the checkpoint file. Required. |
| `REID_DEVICE` | all | `cpu` (default) or `cuda`. `cuda` raises an error if `torch.cuda.is_available()` is False. |
| `REID_REPO` | transreid, clipreid, fastreid | path to a local clone of the official repository (added to `sys.path`). Required for these three. Nothing is cloned by the code. |
| `REID_PREPROC` | all | informational only. Not used for the crop. |

## Settings in the code (check against the official repositories)

- **osnet**: `torchreid.models.build_model(name="osnet_x1_0", num_classes=<from checkpoint>, loss="softmax", pretrained=False)`, then `load_state_dict(strict=True)`. Mean/std ImageNet (0.485, 0.456, 0.406) / (0.229, 0.224, 0.225). Embedding = eval-mode output of the model (feature before the classifier).
- **transreid**: `model.make_model.make_model(cfg, num_class, camera_num=1, view_num=1)` with the config `configs/VeRi/vit_transreid_stride.yml` from `REID_REPO`, with overrides: `MODEL.SIE_CAMERA=False`, `MODEL.SIE_VIEW=False` (zero-shot pass, SIE off), `INPUT.SIZE_TRAIN` and `INPUT.SIZE_TEST` = [256, 128], `MODEL.PRETRAIN_CHOICE='self'` (the full checkpoint is loaded afterwards instead of the ImageNet pretrain path). Mean/std 0.5 / 0.5. Embedding = the model's eval-mode output (global feature).
- **clipreid**: `model.make_model_clipreid.make_model(...)` from `REID_REPO`, same kind of overrides. Mean/std CLIP (0.48145466, 0.4578275, 0.40821073) / (0.26862954, 0.26130258, 0.27577711). Embedding = the model's eval-mode image feature.

Packages not in `requirements.txt` and not installed in the study venv: `torchreid` (osnet), `yacs` (transreid, clipreid; the official `config` package needs it). Install them yourself if you use these encoders.

## Export commands

Run from the kit folder. The split file must exist first (`python make_split.py --data DATASET --out splits/eval_split_v1.json`).
Use the study venv (`/home/raidcsal/workspace/vehicle-reid-study/.venv/bin/python`) or activate it.

```bash
export PYTHONPATH=/home/raidcsal/workspace/vehicle-reid-study
cd /home/raidcsal/workspace/vehicle-reid-study/reid_eval_kit
```

### osnet

```bash
export REID_WEIGHTS=/path/to/osnet_checkpoint.pth
export REID_DEVICE=cpu
python export_templates.py --data DATASET --split splits/eval_split_v1.json --out templates \
    --model-name osnet --preproc letterbox unpad_stretch --encoder encoders.osnet:encode
```

### transreid

```bash
export REID_WEIGHTS=/path/to/transreid_veri_checkpoint.pth
export REID_REPO=/path/to/TransReID
export REID_DEVICE=cpu
python export_templates.py --data DATASET --split splits/eval_split_v1.json --out templates \
    --model-name transreid --preproc letterbox unpad_stretch --encoder encoders.transreid:encode
```

### clipreid

Not runnable yet: no VeRi-776 config is selected (see Open questions). When it is, the command is the same with
`--model-name clipreid --encoder encoders.clipreid:encode` and `REID_REPO=/path/to/CLIP-ReID`.

One model per process: the official repositories both use the top-level packages `model` and `config`.

## Manual downloads (checkpoints)

Nothing is downloaded by the code. The links below are copied from the official READMEs (read on 2026-12-11).
Checkpoint file names are taken from the README where it gives them; otherwise the name is a placeholder and must be checked.

**osnet (torchreid, https://github.com/KaiyangZhou/deep-person-reid)**
- The README gives no file name for `osnet_x1_0` and no vehicle (VeRi) checkpoint.
- Model zoo: https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO (the README says the models moved to Google Drive; the page was not read in full).
- Hugging Face: https://huggingface.co/kaiyangzhou/osnet
- Put the file anywhere and set `REID_WEIGHTS` to it.

**transreid (https://github.com/heshuting555/TransReID, VeRi-776 section of the README)**
- Trained-model links (Google Drive, from the "Trained Models and logs (Size 256)" table, VeRi column, matched by table position; check them on the page):
  - TransReID\* (ViT), model: https://drive.google.com/file/d/1SquTlBhl_pahsa5752KoGDBPY-AZpoSg/view?usp=sharing
  - Baseline (ViT), model: https://drive.google.com/file/d/1Qu13CS5MK1ANsXoYgkX5Kji383SbQbn9/view?usp=sharing
  - TransReID\* (DeiT), model: https://drive.google.com/file/d/1n26yrqTwu8bvaS-L_8mmiPlIrw_2_Ryo/view?usp=sharing
- The README's evaluation example uses `transformer_120.pth` (path `../logs/veri_vit_transreid_stride/transformer_120.pth`). That name is from the README example, not a file the README links.
- Config: `configs/VeRi/vit_transreid_stride.yml` (in the clone).

**clipreid (https://github.com/Syliz517/CLIP-ReID)**
- The README's table has VeRi-776 and VehicleID model links (Google Drive, form `https://drive.google.com/file/d/<ID>/view?usp=share_link`). For VeRi-776 the README gives these IDs:
  - ViT-CLIP-ReID, model ID `1RyfHdOBI2pan_wIGSim5-l6cM4S2WN8e`
  - ViT-CLIP-ReID-SIE-OLP, model ID `1vb-mMGp7q_aqAB1U_uAGsHZ1U9HViOgE`
  - ViT-baseline, model ID `1LeqWNuTGM87JpbhR6tMK2u91ckwlYI1T`
  - CNN-CLIP-ReID, model ID `18s8NkQQwLOgLLpXZwaLed2L-L6ZYrXUN`
- The README's test example uses `ViT-B-16_60.pth` (a name from the example command, not a linked file).
- The README lists only `configs/person/cnn_base.yml` and `configs/person/vit_clipreid.yml`; no VeRi config.

## fastreid (SBS R50-ibn trained on VeRi-776)

- **Model**: FastReID (https://github.com/JDAI-CV/fast-reid) model zoo, VeRi baseline, `SBS(R50-ibn)`: ResNet-50 with IBN and non-local blocks, ImageNet pretrained, trained on VeRi-776. Zoo metrics: Rank-1 97.0 %, mAP 81.9 %, mINP 46.3 %. It is the only VeRi model in `MODEL_ZOO.md`.
- **Config**: `configs/VeRi/sbs_R50-ibn.yml` (extends `configs/Base-SBS.yml`, which extends `configs/Base-bagtricks.yml`). `INPUT.SIZE_TRAIN` and `SIZE_TEST` = [256, 256]. `Base-SBS.yml` sets `WITH_NL: True`, `NECK_FEAT: after`, `POOL_LAYER: GeneralizedMeanPoolingP`, `CLS_LAYER: CircleSoftmax`. The code overrides only `MODEL.BACKBONE.PRETRAIN=False` (no ImageNet download), `MODEL.DEVICE` (from `REID_DEVICE`) and `MODEL.HEADS.NUM_CLASSES` (575, from `heads.classifier.weight` of the checkpoint).
- **Checkpoint**: https://github.com/JDAI-CV/fast-reid/releases/download/v0.1.1/veri_sbs_R50-ibn.pth, saved as `models/veri_sbs_R50-ibn.pth`, 198261759 bytes, sha256 `57fb9c17d88911ea64390bf5427f43511435e7f88f6eed9dbc969d4b611e53cd` (also in `models/SHA256SUMS.txt`). Format: a dict with `model`, `optimizer`, `scheduler`, `iteration`; the encoder uses `model` (418 tensors).
- **FastReID code, pinned commit `41c3d6ff4df7c5e0ba2ecfa2dbfa58575c2856c1`** (2021-03-23, last commit before the head refactor). Not master: the checkpoint was uploaded on 2021-02-03 and its head keys are `heads.classifier.weight` / `heads.bottleneck.0.*`; master (since 883fd4a, 2021-03-23) names them `heads.weight` / `heads.cls_layer`, so master cannot load it with `strict`. The earlier commit 1ed1a13 (which added the zoo link) has a VeRi yaml that does not match its own `defaults.py` (`SOLVER.MAX_ITER`), so 41c3d6f is the pin. `scripts/download_fastreid_veri.sh` does the clone and the checkout.
- **Input**: 256x256 (H x W), BGR crop -> RGB, PIL bicubic resize with antialiasing (`Image.BICUBIC`, aspect ratio not kept), float32 0..255. This is FastReID's dataset test transform (`fastreid/data/transforms/build.py`: `T.Resize(SIZE_TEST, interpolation=3)` + `ToTensor`), the one the zoo metrics were measured with; `demo/predictor.py` uses `cv2.INTER_CUBIC` instead, which does not antialias. Cosine between the two variants (real model): 0.9992-0.9997 on smooth crops of 90-1080 px, 0.968 on a 1080x700 crop with strong pixel noise (worst case), so on our crops (a few hundred px) the choice changes the embedding very little. The model normalises itself with `MODEL.PIXEL_MEAN` / `PIXEL_STD` = ImageNet mean/std times 255 (`Baseline.preprocess_image`), so the encoder does not normalise (no `common.to_model_batch`: it divides by 255).
- **Embedding**: 2048-d, eval-mode output of the head = BN-neck feature `bottleneck(pool(features))`. In this code version the eval output does not depend on `NECK_FEAT` (`before`/`after` only choose the feature used by the triplet loss in training). Not L2-normalised.
- **Loading**: `torch.load(weights_only=True)` + `load_state_dict(strict=True)`; any missing or unexpected key raises. One key is ignored on purpose: `heads.bnneck.num_batches_tracked` (a scalar step counter of a BatchNorm that does not exist in the pinned code; the encoder lists it in `IGNORED_KEYS`). FastReID's `Checkpointer` is not used (it only logs mismatches and needs apex to import).
- **Patches to the clone: none.** One runtime shim in `encoders/fastreid.py` (`_stub_apex`): `fastreid/utils/checkpoint.py` and `fastreid/layers/batch_norm.py` do `from apex import ...` at import time and raise if apex is missing; apex is only used for multi-GPU training, so the encoder puts a small stub module (`DistributedDataParallel`, `SyncBatchNorm` taken from `torch.nn`) in `sys.modules` before importing fastreid. A real apex install is used if present.
- **Extra packages** (found by importing; added to `requirements-models.txt` and `requirements-models-cuda.txt`): `termcolor` (new) and `yacs` (already listed). `gdown` (only imported lazily for ImageNet pretrain downloads, which are off), `tabulate`, `faiss` and `apex` are not needed at inference.
- **Caveat**: the checkpoint is trained on VeRi-776, so it is not zero-shot with respect to VeRi-776, only with respect to our tracking data.
- Tests: `encoders/tests/test_encoders.py`, class `FastReidRealModelTests` (skipped when `external/fast-reid`, the checkpoint, yacs or termcolor is missing). It compares the encoder to 1e-5 with a reference built in the test itself: `get_cfg` + `build_model` + `load_state_dict(strict=False)` (checks that the only unexpected key is `heads.bnneck.num_batches_tracked`) and FastReID's own `build_transforms(cfg, is_train=False)`. A second test prints the cosine to the cv2 variant.

### Download

```bash
bash scripts/download_fastreid_veri.sh      # clone + checkout of the pinned commit, checkpoint, sha256 check; skips what exists
export REID_WEIGHTS=$PWD/models/veri_sbs_R50-ibn.pth REID_REPO=$PWD/external/fast-reid REID_DEVICE=cuda
PYTHONPATH=$PWD .venv-models/bin/python -m problem_extractor.full_eval  # venv310/bin/python on the CUDA server --config <yaml> \
    --encoder encoders.fastreid:encode --model-name fastreid --work <dir outside the repository> --device cuda
```

`scripts/run_zero_shot.sh` takes `MODELS="fastreid"` (or add it to the list) and sets `REID_WEIGHTS` and `REID_REPO` itself.

### Manual route (server without internet)

On a machine with internet:

```bash
git clone https://github.com/JDAI-CV/fast-reid && git -C fast-reid checkout 41c3d6ff4df7c5e0ba2ecfa2dbfa58575c2856c1
curl -L --fail -o veri_sbs_R50-ibn.pth https://github.com/JDAI-CV/fast-reid/releases/download/v0.1.1/veri_sbs_R50-ibn.pth
sha256sum veri_sbs_R50-ibn.pth     # must be 57fb9c17d88911ea64390bf5427f43511435e7f88f6eed9dbc969d4b611e53cd
```

(or the repository zip of that commit: https://github.com/JDAI-CV/fast-reid/archive/41c3d6ff4df7c5e0ba2ecfa2dbfa58575c2856c1.zip, unzip it and rename the folder to `fast-reid`.) Copy to the server:

```bash
scp veri_sbs_R50-ibn.pth USER@SERVER:vehicle-reid-study/models/
scp -r fast-reid USER@SERVER:vehicle-reid-study/external/        # without the .git folder is fine
```

On the server check `sha256sum models/veri_sbs_R50-ibn.pth` against `models/SHA256SUMS.txt`, install `termcolor` (`pip install -r requirements-models.txt`, or `requirements-models-cuda.txt` in the `venv310` environment; copy the wheel the same way if pip has no network), then run `bash scripts/download_fastreid_veri.sh`: it keeps both existing items, verifies the sha256 and prints the `export` lines (for a copy without `.git` it only reminds you of the pinned commit).

## student (distilled from the fastreid teacher)

`encoders/student.py`: a small student trained by `distill/` (`docs/DISTILLATION.md`), 128 or 256-d embedding. `REID_WEIGHTS` = the checkpoint `experiments/<id>/best.pth` (the student configuration is stored inside, so no `REID_REPO`); input and resize are the fastreid ones (PIL bicubic to 256x256, then the student resizes to its own input inside the model). `EMBEDDING_DIM` is read from the checkpoint. `scripts/run_zero_shot.sh` takes `MODELS="student"` with `STUDENT_CHECKPOINT`. Like fastreid it is trained on VeRi-776.

## Zero-shot or trained on VeRi-776

- **osnet**: the README lists no VeRi-776 checkpoint. Any osnet checkpoint you choose is zero-shot on vehicles only if it was not trained on vehicle data. Which checkpoint to use is not decided.
- **transreid**: the links above are the README's VeRi-776 trained models. They are trained on VeRi-776, so they are not zero-shot with respect to VeRi-776.
- **fastreid**: trained on VeRi-776, not zero-shot with respect to VeRi-776 (see its section).
- **clipreid**: the VeRi-776 links above are trained on VeRi-776, so they are not zero-shot with respect to VeRi-776. The `SIE-OLP` variant uses SIE, which conflicts with the SIE-off setting used here.

## Open questions

1. Which osnet checkpoint to use (none for vehicles is listed in the README).
2. Which CLIP-ReID config to use for VeRi-776 (none is listed). `encoders/clipreid.py` raises until `OFFICIAL_CONFIG` is set.
3. SIE off vs. checkpoints trained with SIE: a checkpoint with SIE keys (`sie_embed`) will fail `load_state_dict(strict=True)` when SIE is off. Not tested with a real checkpoint.
4. `export_templates.py` writes `manifest.json` at the end of each mode and overwrites any manifest written earlier. The `write_manifest` helper in `encoders/common.py` (checkpoint sha256, device, torch version) is therefore lost unless it is called after the export, and then the exporter's `split_sha256` is replaced with null. Decide the order or merge.
5. The official module paths (`model.make_model`, `model.make_model_clipreid`, `config`) and the signature of `make_model` were written from memory of the repositories; they have not been checked against a clone.
