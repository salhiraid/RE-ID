#!/usr/bin/env bash
# Driver for the vehicle re-ID study (paths are relative to the study root; run from anywhere).
#   bash .claude/skills/run-vehicle-reid-study/driver.sh <command>
# Commands:
#   check         unit tests of dataset_generator, problem_extractor, reid_eval_kit and encoders (fast, ~1 min)
#   selftest      reid_eval_kit selftest on synthetic data, end to end (several minutes)
#   make-data     synthetic 24-video dataset + eval split in $WORK (default /tmp/study_smoke)
#   zero-shot     make-data, then scripts/run_zero_shot.sh with MODELS (default transreid)
#   encoder-load  load each encoder with its real checkpoint and encode one dummy crop
# Environment: WORK (scratch dir, outside the repo), MODELS, DEVICE (cpu|cuda, default cpu).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
KIT="$ROOT/reid_eval_kit"
PY="$ROOT/.venv/bin/python"          # study venv: kit, dataset_generator, problem_extractor
PYM="$ROOT/.venv-models/bin/python"  # model venv: torch 2.9.1, timm, yacs, torchreid
WORK="${WORK:-/tmp/study_smoke}"
DEVICE="${DEVICE:-cpu}"
MODELS="${MODELS:-transreid}"

make_data() {
  mkdir -p "$WORK"
  if [[ ! -f "$WORK/split.json" ]]; then
    PYTHONPATH="$KIT" "$PY" -c "
from reid_eval.synthetic import make_fake_dataset
make_fake_dataset('$WORK/dataset', n_videos=24, n_sites=4, tracklets=(4, 5), crops=(6, 8), seed=3)"
    # make_split must run from the kit folder (it imports reid_data)
    (cd "$KIT" && "$PY" make_split.py --data "$WORK/dataset" --n-val 6 --n-test 14 --out "$WORK/split.json")
  fi
  echo "synthetic data: $WORK/dataset  split: $WORK/split.json"
}

check() {
  local rc=0
  (cd "$ROOT" && "$PY" -m unittest discover -s dataset_generator/tests -t .) || rc=1
  (cd "$ROOT" && "$PY" -m unittest discover -s problem_extractor/tests -t .) || rc=1
  (cd "$KIT" && "$PY" -m unittest discover -s tests -t .) || rc=1
  (cd "$ROOT" && PYTHONPATH=. "$PYM" -m unittest discover -s encoders/tests -t .) || rc=1
  echo "check exit=$rc"
  return $rc
}

encoder_load() {
  # one dummy BGR crop through each real encoder; prints the embedding shape or the error
  local rc=0 m
  for m in transreid clipreid osnet; do
    local w r=""
    case $m in
      transreid) w="$ROOT/models/transreid_veri_vit.pth"; r="$ROOT/external/TransReID" ;;
      clipreid)  w="$ROOT/models/clipreid_veri_vit.pth";  r="$ROOT/external/CLIP-ReID" ;;
      osnet)     w="" ;;  # no osnet checkpoint on disk (none chosen, see docs/ENCODERS.md)
    esac
    if [[ -n "$w" && ! -f "$w" ]]; then echo "$m: SKIP no checkpoint at $w"; rc=1; continue; fi
    if [[ -z "$w" ]]; then echo "$m: SKIP no checkpoint chosen (REID_WEIGHTS unset)"; rc=1; continue; fi
    if PYTHONPATH="$ROOT" REID_WEIGHTS="$w" REID_REPO="$r" REID_DEVICE="$DEVICE" "$PYM" -c "
import numpy as np, importlib
enc = importlib.import_module('encoders.$m').encode
out = enc([np.full((224, 224, 3), 128, np.uint8)])
print('$m: OK embedding', out.shape, out.dtype)" 2>"$WORK/encoder_$m.err"; then
      :
    else
      echo "$m: FAIL $(tail -1 "$WORK/encoder_$m.err")  (full log: $WORK/encoder_$m.err)"; rc=1
    fi
  done
  return $rc
}

mkdir -p "$WORK"
case "${1:-}" in
  check)        check ;;
  selftest)     (cd "$KIT" && "$PY" selftest.py --quick --workdir "$WORK/selftest") ;;
  make-data)    make_data ;;
  zero-shot)    make_data
                rm -rf "$WORK/templates" "$WORK/results"
                MODELS="$MODELS" DEVICE="$DEVICE" PY="$PYM" "$ROOT/scripts/run_zero_shot.sh" \
                  "$WORK/dataset" "$WORK/split.json" "$WORK/templates" "$WORK/results" ;;
  encoder-load) encoder_load ;;
  *) echo "usage: $0 {check|selftest|make-data|zero-shot|encoder-load}"; exit 2 ;;
esac
