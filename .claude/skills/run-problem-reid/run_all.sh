#!/usr/bin/env bash
# Problem re-ID, end to end: unit tests, dry run, full build, encoder evaluation, one SUMMARY.txt.
#   bash .claude/skills/run-problem-reid/run_all.sh <config.yaml> <encoder spec> <results_dir>
#   <encoder spec>  module:function or path/to/file.py:function
#   SKIP_TESTS=1    skip the unit tests
#   PYTHON=/path    python to use (default: <repo>/.venv/bin/python if it exists, else python3)
# Writes <results_dir>/logs/{tests,dry_run,build,reid}.log, <results_dir>/reid/ and <results_dir>/SUMMARY.txt.
# Refuses a results_dir that already has output, and an out_dir or results_dir inside the git repository.
# Stops at the first failing step and names it. Deletes nothing.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"

die() { echo "run_all: $*" >&2; exit 1; }
abspath() { python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"; }

check_outside_repo() {  # check_outside_repo <folder> <label>: refuse a folder inside the git repository
  local probe="$1" top
  while [[ ! -d "$probe" ]]; do probe="$(dirname "$probe")"; done
  if command -v git >/dev/null 2>&1 && top="$(git -C "$probe" rev-parse --show-toplevel 2>/dev/null)"; then
    case "$1/" in
      "$top/"*) die "$2 $1 is inside the git repository $top; use a folder outside it" ;;
    esac
  fi
}

[[ $# -eq 3 ]] || die "usage: run_all.sh <config.yaml> <encoder spec> <results_dir>"
CONFIG="$(abspath "$1")"
ENCODER="$2"
RESULTS="$(abspath "$3")"
[[ -f "$CONFIG" ]] || die "config not found: $CONFIG"

if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="python3"
fi
echo "python: $PY"

OUT_DIR="$(abspath "$("$PY" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["out_dir"])' "$CONFIG")")"
check_outside_repo "$OUT_DIR" "out_dir"
check_outside_repo "$RESULTS" "results_dir"

for item in SUMMARY.txt logs reid; do
  [[ ! -e "$RESULTS/$item" ]] || die "results_dir already has output; use a new folder ($RESULTS/$item exists)"
done
mkdir -p "$RESULTS/logs"
LOGS="$RESULTS/logs"
cd "$ROOT"

run_step() {  # run_step <name> <log> <command...>: full output to the log, last line to the terminal
  local name="$1" log="$2"
  shift 2
  echo "== $name"
  if ! "$@" >"$log" 2>&1; then
    echo "run_all: step '$name' FAILED (log: $log)" >&2
    tail -n 5 "$log" >&2
    exit 1
  fi
  echo "   $(tail -n 1 "$log")"
}

if [[ "${SKIP_TESTS:-0}" == "1" ]]; then
  echo "skipped (SKIP_TESTS=1)" >"$LOGS/tests.log"
  echo "== tests skipped (SKIP_TESTS=1)"
else
  run_step tests "$LOGS/tests.log" "$PY" -m unittest discover -s problem_extractor/tests -t .
fi
run_step dry_run "$LOGS/dry_run.log" "$PY" -m problem_extractor --config "$CONFIG" --dry_run
run_step build "$LOGS/build.log" "$PY" -m problem_extractor --config "$CONFIG"
run_step reid "$LOGS/reid.log" "$PY" -m problem_extractor.reid_problem \
  --dataset "$OUT_DIR/problem_set_v2" --encoder "$ENCODER" --out "$RESULTS/reid" --device cpu

COMMIT="unknown (not a git checkout)"
if command -v git >/dev/null 2>&1 && COMMIT_ID="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null)"; then
  COMMIT="$COMMIT_ID"
  if [[ -n "$(git -C "$ROOT" status --porcelain 2>/dev/null)" ]]; then COMMIT+=" (uncommitted changes present)"; fi
fi

{
  echo "commit: $COMMIT"
  echo "config: $CONFIG"
  echo "encoder: $ENCODER"
  echo "dry run: $(tail -n 1 "$LOGS/dry_run.log")"
  echo "build: $(tail -n 1 "$LOGS/build.log")"
  echo "reid: $(tail -n 1 "$LOGS/reid.log")"
  "$PY" -c '
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
switches = [p for f in sorted((out / "problems").glob("*/problems.json"))
            for p in json.loads(f.read_text()) if p["type"] == "switch"]
with_frame = [p for p in switches if p["frame"] is not None]
no_box = [p for p in switches if "no box" in p.get("note", "")]
mismatches = json.loads((out / "problems" / "summary.json").read_text())["switch_gt_mismatches"]
print(f"switch problems with frame: {len(with_frame)} of {len(switches)}")
print(f"switch problems with \"no box\" note: {len(no_box)}")
print(f"identity mismatches (switch K not among the GT ids of h1 or h2): {len(mismatches)}")
for m in mismatches:
    print("  " + json.dumps(m, sort_keys=True))
' "$OUT_DIR"
} >"$RESULTS/SUMMARY.txt"

echo "summary: $RESULTS/SUMMARY.txt"
