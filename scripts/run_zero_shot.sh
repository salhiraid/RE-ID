#!/usr/bin/env bash
# Zero-shot inference + evaluation of the encoders on a dataset in the kit format.
# Usage:
#   scripts/run_zero_shot.sh DATASET_DIR SPLIT_JSON TEMPLATES_DIR RESULTS_DIR
#     DATASET_DIR   dataset root (videos/<id>/meta.json, see reid_eval_kit/DATASET_FORMAT.md)
#     SPLIT_JSON    split file (created by reid_eval_kit/make_split.py, or created if missing)
#     TEMPLATES_DIR where the embeddings are written (one folder per model and mode)
#     RESULTS_DIR   where the evaluation reports are written
# Environment (defaults point at the files downloaded in models/ and external/):
#   PY           python of the model environment (default .venv-models/bin/python)
#   DEVICE       cpu or cuda (default cpu)
#   MODELS       space-separated subset of: transreid clipreid osnet fastreid student (default: the first three;
#                fastreid needs scripts/download_fastreid_veri.sh first and is trained on VeRi-776;
#                student = a distilled student, needs STUDENT_CHECKPOINT=experiments/<id>/best.pth, see docs/DISTILLATION.md)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATASET_DIR="${1:?dataset root}"
SPLIT_JSON="${2:?split json}"
TEMPLATES_DIR="${3:?templates dir}"
RESULTS_DIR="${4:?results dir}"

PY="${PY:-$ROOT/.venv-models/bin/python}"
DEVICE="${DEVICE:-cpu}"
MODELS="${MODELS:-transreid clipreid osnet}"
KIT="$ROOT/reid_eval_kit"

# checkpoint and official repository per encoder
declare -A WEIGHTS=(
  [transreid]="$ROOT/models/transreid_veri_vit.pth"
  [clipreid]="$ROOT/models/clipreid_veri_vit.pth"
  [osnet]=""            # torchreid model zoo downloads its own weights (not vehicle-trained)
  [fastreid]="$ROOT/models/veri_sbs_R50-ibn.pth"
  [student]="${STUDENT_CHECKPOINT:-}"   # distilled student (distill/train.py); no repository needed
)
declare -A REPO=(
  [transreid]="$ROOT/external/TransReID"
  [clipreid]="$ROOT/external/CLIP-ReID"
  [osnet]=""
  [fastreid]="$ROOT/external/fast-reid"
  [student]=""
)
MODEL_NAME_TAG=""

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export REID_DEVICE="$DEVICE"

if [[ ! -f "$SPLIT_JSON" ]]; then
  echo "[split] creating $SPLIT_JSON"
  (cd "$KIT" && "$PY" make_split.py --data "$DATASET_DIR" --out "$SPLIT_JSON")
fi

for m in $MODELS; do
  echo "=== $m ==="
  [[ "$m" != student || -n "${WEIGHTS[student]}" ]] || { echo "set STUDENT_CHECKPOINT=experiments/<id>/best.pth for the student"; exit 1; }
  if [[ -n "${WEIGHTS[$m]}" ]]; then
    [[ -f "${WEIGHTS[$m]}" ]] || { echo "missing checkpoint ${WEIGHTS[$m]}"; exit 1; }
    export REID_WEIGHTS="${WEIGHTS[$m]}"
  fi
  if [[ -n "${REPO[$m]}" ]]; then
    [[ -d "${REPO[$m]}" ]] || { echo "missing official repository ${REPO[$m]}"; exit 1; }
    export REID_REPO="${REPO[$m]}"
  fi
  (cd "$KIT" && "$PY" export_templates.py --data "$DATASET_DIR" --split "$SPLIT_JSON" \
      --out "$TEMPLATES_DIR" --model-name "$m" --preproc letterbox unpad_stretch \
      --encoder "encoders.${m}:encode")
done

# evaluate every exported model (one template folder per model and mode)
(cd "$KIT" && "$PY" run_eval.py --data "$DATASET_DIR" --templates "$TEMPLATES_DIR" \
    --split "$SPLIT_JSON" --out "$RESULTS_DIR" --variants full plain thr-video thr-site site-gallery)
echo "results: $RESULTS_DIR"
