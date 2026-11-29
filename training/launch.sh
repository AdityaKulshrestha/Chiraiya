#!/usr/bin/env bash
# Launch training. Extra args are passed to train.py (e.g. --smoke, train.epochs=5, run_name=exp2).
# Needs HF_TOKEN in the environment if the model repos are gated (never hardcode it here).
set -euo pipefail
TRAIN_DIR="$(dirname "$(readlink -f "$0")")"
PROJECT_DIR="$(dirname "$TRAIN_DIR")"
ROOT="${CHIRAIYA_ROOT:-$PROJECT_DIR/workspace}"   # keep in sync with `paths` in training/config.yaml
export HF_HOME="${HF_HOME:-$ROOT/hf_cache}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONUNBUFFERED=1
mkdir -p "$ROOT/checkpoints" "$ROOT/logs" "$ROOT/cache"
exec "$PROJECT_DIR/.venv/bin/python" "$TRAIN_DIR/train.py" --config "$TRAIN_DIR/config.yaml" "$@"
