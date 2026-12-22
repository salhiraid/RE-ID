#!/usr/bin/env bash
# Fetch what the fastreid encoder needs: the fast-reid code (pinned commit) and the VeRi-776 SBS(R50-ibn) checkpoint.
# Idempotent: existing folder / file are kept (never overwritten, never deleted). Needs git, curl, sha256sum.
# No internet on the server? See "Manual route" in docs/ENCODERS.md.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMMIT=41c3d6ff4df7c5e0ba2ecfa2dbfa58575c2856c1   # last commit whose head layout matches the released checkpoint
REPO_URL=https://github.com/JDAI-CV/fast-reid
CKPT_URL=https://github.com/JDAI-CV/fast-reid/releases/download/v0.1.1/veri_sbs_R50-ibn.pth
REPO_DIR="$ROOT/external/fast-reid"
CKPT="$ROOT/models/veri_sbs_R50-ibn.pth"

if [[ -d "$REPO_DIR" ]]; then
  echo "[repo] $REPO_DIR exists, kept"
else
  mkdir -p "$ROOT/external"
  git clone "$REPO_URL" "$REPO_DIR"
  git -C "$REPO_DIR" checkout "$COMMIT"
fi
if [[ -e "$REPO_DIR/.git" ]]; then
  echo "[repo] commit $(git -C "$REPO_DIR" rev-parse HEAD)"
  [[ "$(git -C "$REPO_DIR" rev-parse HEAD)" == "$COMMIT" ]] || echo "WARNING: $REPO_DIR is not at the pinned commit $COMMIT (the checkpoint may not load)"
else
  echo "[repo] no .git folder in $REPO_DIR (zip or scp copy): make sure it is commit $COMMIT"
fi

if [[ -f "$CKPT" ]]; then
  echo "[checkpoint] $CKPT exists, kept"
else
  mkdir -p "$ROOT/models"
  curl -L --fail -o "$CKPT.part" "$CKPT_URL"
  mv "$CKPT.part" "$CKPT"
fi

expected="$(awk '$2 == "veri_sbs_R50-ibn.pth" {print $1}' "$ROOT/models/SHA256SUMS.txt")"
actual="$(sha256sum "$CKPT" | awk '{print $1}')"
if [[ -z "$expected" || "$expected" != "$actual" ]]; then
  echo "ERROR: sha256 mismatch for $CKPT" >&2
  echo "  expected (models/SHA256SUMS.txt): ${expected:-<no entry>}" >&2
  echo "  actual:                           $actual" >&2
  echo "The file was kept; delete it yourself and download again if it is corrupt." >&2
  exit 1
fi
echo "[checkpoint] sha256 ok"

cat <<EOF

Next (packages: pip install -r requirements-models.txt, or requirements-models-cuda.txt in venv310 on the CUDA server; both include termcolor and yacs for fastreid):
  export REID_WEIGHTS=$CKPT
  export REID_REPO=$REPO_DIR
  export REID_DEVICE=cuda    # or cpu
  cd $ROOT && PYTHONPATH=$ROOT .venv-models/bin/python -m problem_extractor.full_eval --config <yaml> \\
      --encoder encoders.fastreid:encode --model-name fastreid --work <dir outside the repository> --device cuda
  (use venv310/bin/python instead of .venv-models/bin/python on the CUDA server)
EOF
