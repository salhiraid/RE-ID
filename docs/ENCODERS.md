# Encoders for the evaluation kit

Three encoders produce the embeddings that `reid_eval_kit/export_templates.py` reads (see `reid_eval_kit/TEMPLATE_FORMAT.md`).
Code: `encoders/osnet.py`, `encoders/transreid.py`, `encoders/clipreid.py`, shared helpers in `encoders/common.py`.
Each one is used through `--encoder encoders.<name>:encode`, with the study folder on `PYTHONPATH`.

Common to all three: input 256x128 (H x W), RGB, PIL bicubic resize (aspect ratio not kept), the crop is already cut by the exporter
(`letterbox` or `unpad_stretch`). The output is the raw feature (no L2 normalisation; the evaluation normalises).

## Environment variables

| variable | used by | meaning |
|---|---|---|
| `REID_WEIGHTS` | all | path to the checkpoint file. Required. |
| `REID_DEVICE` | all | `cpu` (default) or `cuda`. `cuda` raises an error if `torch.cuda.is_available()` is False. |
| `REID_REPO` | transreid, clipreid | path to a local clone of the official repository (added to `sys.path`). Required for these two. Nothing is cloned by the code. |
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

## Zero-shot or trained on VeRi-776

- **osnet**: the README lists no VeRi-776 checkpoint. Any osnet checkpoint you choose is zero-shot on vehicles only if it was not trained on vehicle data. Which checkpoint to use is not decided.
- **transreid**: the links above are the README's VeRi-776 trained models. They are trained on VeRi-776, so they are not zero-shot with respect to VeRi-776.
- **clipreid**: the VeRi-776 links above are trained on VeRi-776, so they are not zero-shot with respect to VeRi-776. The `SIE-OLP` variant uses SIE, which conflicts with the SIE-off setting used here.

## Open questions

1. Which osnet checkpoint to use (none for vehicles is listed in the README).
2. Which CLIP-ReID config to use for VeRi-776 (none is listed). `encoders/clipreid.py` raises until `OFFICIAL_CONFIG` is set.
3. SIE off vs. checkpoints trained with SIE: a checkpoint with SIE keys (`sie_embed`) will fail `load_state_dict(strict=True)` when SIE is off. Not tested with a real checkpoint.
4. `export_templates.py` writes `manifest.json` at the end of each mode and overwrites any manifest written earlier. The `write_manifest` helper in `encoders/common.py` (checkpoint sha256, device, torch version) is therefore lost unless it is called after the export, and then the exporter's `split_sha256` is replaced with null. Decide the order or merge.
5. The official module paths (`model.make_model`, `model.make_model_clipreid`, `config`) and the signature of `make_model` were written from memory of the repositories; they have not been checked against a clone.
