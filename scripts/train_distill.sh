#!/usr/bin/env bash
# Distill the FastReID teacher (2048-d) into a small student on VeRi-776 (GPU server).
# Usage:
#   VERI_ROOT=/data/VeRi scripts/train_distill.sh configs/distill/<id>.yaml [extra args of python -m distill.train]
#   e.g. scripts/train_distill.sh configs/distill/osnet_x0_5_e128.yaml --set train.epochs=60 --device cuda
#        scripts/train_distill.sh configs/distill/osnet_x0_5_e128.yaml --resume
# Environment:
#   VERI_ROOT     (required) VeRi-776 folder with image_train / image_query / image_test
#   PY            python of the training environment (default: venv310/bin/python if it exists, else .venv-models/bin/python)
#   REID_WEIGHTS  teacher checkpoint (default models/veri_sbs_R50-ibn.pth)
#   REID_REPO     fast-reid clone     (default external/fast-reid)
#   REID_DEVICE   cpu | cuda | cuda:N (default cuda if torch sees a GPU, else cpu)
# Artifacts: experiments/<id>/ (id = config file name without .yaml); a line is appended to experiments/LOG.md.
# Configs: configs/distill/*.yaml, keys in docs/DISTILLATION.md. Needs the packages of requirements-models*.txt.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG="${1:?config yaml, e.g. configs/distill/osnet_x0_5_e128.yaml}"
shift
CONFIG="$(realpath "$CONFIG" 2>/dev/null || echo "$CONFIG")"   # absolute: the python call runs from the repo root

: "${VERI_ROOT:?set VERI_ROOT to the VeRi-776 folder (with image_train, image_query, image_test)}"
VERI_ROOT="$(realpath "$VERI_ROOT" 2>/dev/null || echo "$VERI_ROOT")"
[[ -d "$VERI_ROOT/image_train" ]] || { echo "$VERI_ROOT/image_train not found"; exit 1; }
[[ -f "$CONFIG" ]] || { echo "config $CONFIG not found"; exit 1; }

if [[ -z "${PY:-}" ]]; then
  if [[ -x "$ROOT/venv310/bin/python" ]]; then PY="$ROOT/venv310/bin/python"; else PY="$ROOT/.venv-models/bin/python"; fi
fi
[[ -x "$PY" ]] || { echo "python $PY not found: activate the environment (e.g. source venv310/bin/activate; PY=\$(which python))"; exit 1; }

export VERI_ROOT
export REID_WEIGHTS="${REID_WEIGHTS:-$ROOT/models/veri_sbs_R50-ibn.pth}"
export REID_REPO="${REID_REPO:-$ROOT/external/fast-reid}"
[[ -f "$REID_WEIGHTS" ]] || { echo "teacher checkpoint $REID_WEIGHTS missing: run scripts/download_fastreid_veri.sh"; exit 1; }
[[ -d "$REID_REPO" ]] || { echo "fast-reid clone $REID_REPO missing: run scripts/download_fastreid_veri.sh"; exit 1; }
if [[ -z "${REID_DEVICE:-}" ]]; then
  REID_DEVICE="$("$PY" -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')"
fi
export REID_DEVICE
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# experiment id: the `id:` key of the config if it has one (distill.train falls back to the file name), else the file name
ID="$("$PY" -c 'import sys, yaml; d = yaml.safe_load(open(sys.argv[1])) or {}; print(d.get("id") or sys.argv[2])' "$CONFIG" "$(basename "$CONFIG" .yaml)")"
echo "[train_distill] config=$CONFIG id=$ID device=$REID_DEVICE data=$VERI_ROOT python=$PY"
(cd "$ROOT" && "$PY" -m distill.train --config "$CONFIG" "$@")

cat <<MSG

[train_distill] done. Next:
  # VeRi evaluation of the best epoch (add --flip-test for the flip-averaged number)
  $PY -m distill.eval_veri --model student --checkpoint experiments/$ID/best.pth --data-root $VERI_ROOT --device $REID_DEVICE --out experiments/$ID/eval.json
  # table of all trained students (+ the teacher row when experiments/teacher_reference.json exists)
  $PY -m distill.compare --experiments experiments --md experiments/compare.md
  # use the student as the encoder of the full evaluation
  REID_WEIGHTS=experiments/$ID/best.pth $PY -m problem_extractor.full_eval ... --encoder encoders.student:encode --model-name $ID
MSG
