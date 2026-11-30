#!/usr/bin/env bash
# Launch GRPO post-training. Extra args are config overrides (e.g. grpo.max_steps=20 run_name=smoke grpo.trainable=all).
# Needs HF_TOKEN in the environment if the model repos are gated (never hardcode it here).
set -euo pipefail
POST_DIR="$(dirname "$(readlink -f "$0")")"
PROJECT_DIR="$(dirname "$POST_DIR")"
ROOT="${CHIRAIYA_ROOT:-$PROJECT_DIR/workspace}"   # keep in sync with `paths` in post_training/config.yaml
export HF_HOME="${HF_HOME:-$ROOT/hf_cache}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONUNBUFFERED=1
mkdir -p "$ROOT/checkpoints" "$ROOT/logs"
exec "$PROJECT_DIR/.venv/bin/python" "$POST_DIR/grpo.py" --config "$POST_DIR/config.yaml" "$@"
