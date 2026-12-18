---
name: full-eval-setup
description: Prepare the GPU server for the full-dataset evaluation (checkout, venv, CUDA check, config file with the data paths). Use when asked to set up, install, configure, or prepare the full evaluation, full_eval, the track set, or the config for it.
---

# Full evaluation: setup (once per machine)

Run from the repo root. Contract: `docs/FULL_EVAL.md`.

## 1. Code and environment

```bash
git checkout problem-reid-v2 && git pull          # commit ced5291 or later
source venv310/bin/activate
pip install -r requirements-models-cuda.txt       # only if the venv is not set up yet
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

The git-ignored `external/` clones need these local patches (they are not in the repo):
- `external/CLIP-ReID/model/make_model.py` line 64 and `make_model_clipreid.py` line 86: `clip_model.to("cuda" if torch.cuda.is_available() else "cpu")`.
- `external/CLIP-ReID/model/make_model_clipreid.py` line 204: `clip.tokenize(ctx_init).to(token_embedding.weight.device)`.
- `external/TransReID/model/backbones/vit_pytorch.py`: `import collections.abc as container_abcs` instead of the `torch._six` import.
- CLIP-ReID also needs its base weights (`RN50.pt` for the CNN checkpoint) in `~/.cache/clip/` (no download on the server).

## 2. Config

```bash
cp configs/problem_extractor.yaml /home/Raid/Data/fe_config.yaml
```
Edit the copy:
```yaml
eval_all: <folder with the *_vehicle.*.txt eval files>
tracking_dir: <folder with <id>/<id>.txt>
videos_dir: <folder with the real videos>
annotation_dir: <folder with <id>.xml (CVAT)>
calibration_dir: <folder with <id>.xml calibrations>
out_dir: /home/Raid/Data/fe_out        # outside the git repo
frame_base: 0
window_frames: 60
```
Each video must have the frame size its calibration expects (live window when the calibration has one, else the
calibrated image). A video that does not match fails with both sizes named; the other videos continue.

## 3. Check before the long run

```bash
python -m unittest discover -s problem_extractor/tests -t .      # last line: OK
python -m problem_extractor --config /home/Raid/Data/fe_config.yaml --dry_run   # problems only, no crops
```
Next: `full-eval-run`.
