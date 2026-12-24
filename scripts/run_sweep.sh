#!/usr/bin/env bash
# Unattended distillation sweep on the GPU server: first a PREFLIGHT (a tiny real training + evaluation of every run, with a time estimate:
# experiments/sweep/preflight.md), then the runs of configs/distill/sweep.yaml on a GPU pool (stage O = the OSNet grid first, then stage A), then
# experiments/sweep/compare.md, experiments/sweep/osnet_report.md (python -m distill.compare_osnet) and (with --top) problem_extractor.full_eval of the best runs.
# Everything after the script name goes to `python -m distill.sweep`.
# Usage:
#   VERI_ROOT=/data/VeRi scripts/run_sweep.sh --dry-run                      # the plan, nothing runs
#   VERI_ROOT=/data/VeRi scripts/run_sweep.sh --preflight-only --gpus 2 3    # only the preflight table (does every config work, how long will it take)
#   VERI_ROOT=/data/VeRi nohup scripts/run_sweep.sh --gpus 2 3 \
#       --top 3 --full-eval-config /home/Raid/Data/fe_config.yaml --work /home/Raid/Data/fe_work > logs/sweep_main.out 2>&1 &
#   # or inside tmux:  tmux new -s sweep  ->  VERI_ROOT=... scripts/run_sweep.sh ...   (detach with Ctrl-b d)
# Options: --gpus IDS  --max-hours H  --epochs N (default 60)  --stages O1..O5 A (O = all O*)  --only ID...  --max-runs N  --seed S  --label-map FILE
#          (default experiments/label_map.json)  --min-free-mib N|auto (default auto)  --gpu-wait-hours H  --allow-scratch  --experiments DIR (default experiments/sweep)  --top N --full-eval-config YAML --work DIR  --dry-run
#          --no-preflight  --preflight-only  --preflight-strict   (python -m distill.sweep --help)
# Watch: cat experiments/sweep/sweep_status.md ; tail -f logs/sweep/<id>.log.  Stop: kill <pid> (SIGTERM; checkpoints stay, rerun the same command to resume).
# After a reboot or a stop: run the SAME command again (finished runs are skipped, interrupted ones resume; add --no-preflight to skip the repeated preflight).
# Environment:
#   VERI_ROOT     (required) VeRi-776 folder with image_train / image_query / image_test
#   PY            python of the training environment (default: venv310/bin/python if it exists, else .venv-models/bin/python)
#   REID_WEIGHTS  teacher checkpoint (default models/veri_sbs_R50-ibn.pth)
#   REID_REPO     fast-reid clone     (default external/fast-reid)
# Needs experiments/label_map.json (python -m distill.check_labels --write-map). ImageNet weights are read from models/pretrained/<backbone>.pth or
# models/<backbone>_imagenet.pth; a run whose backbone has no such file is SKIPPED (listed with the download links) unless --allow-scratch (nothing is downloaded).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${VERI_ROOT:?set VERI_ROOT to the VeRi-776 folder (with image_train, image_query, image_test)}"
VERI_ROOT="$(realpath "$VERI_ROOT" 2>/dev/null || echo "$VERI_ROOT")"
[[ -d "$VERI_ROOT/image_train" ]] || { echo "$VERI_ROOT/image_train not found"; exit 1; }

if [[ -z "${PY:-}" ]]; then
  if [[ -x "$ROOT/venv310/bin/python" ]]; then PY="$ROOT/venv310/bin/python"; else PY="$ROOT/.venv-models/bin/python"; fi
fi
[[ -x "$PY" ]] || { echo "python $PY not found: activate the environment (e.g. source venv310/bin/activate; PY=\$(which python))"; exit 1; }

export VERI_ROOT
export REID_WEIGHTS="${REID_WEIGHTS:-$ROOT/models/veri_sbs_R50-ibn.pth}"
export REID_REPO="${REID_REPO:-$ROOT/external/fast-reid}"
[[ -f "$REID_WEIGHTS" ]] || { echo "teacher checkpoint $REID_WEIGHTS missing: run scripts/download_fastreid_veri.sh"; exit 1; }
[[ -d "$REID_REPO" ]] || { echo "fast-reid clone $REID_REPO missing: run scripts/download_fastreid_veri.sh"; exit 1; }
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export SWEEP_LAUNCH="cd $PWD && VERI_ROOT=$VERI_ROOT $(printf '%q ' "$ROOT/scripts/run_sweep.sh" "$@")"   # shown at the top of experiments/sweep/sweep_status.md

mkdir -p "$ROOT/logs"
exec "$PY" -m distill.sweep "$@"
