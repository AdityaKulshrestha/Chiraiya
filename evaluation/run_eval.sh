#!/usr/bin/env bash
# Evaluate a checkpoint. Extra args are config overrides, e.g.
#   ./evaluation/run_eval.sh checkpoint.run_name=exp2 checkpoint.which=latest max_samples=50
#   ./evaluation/run_eval.sh --prepare-only          # just download/cache the benchmark
# Needs HF_TOKEN in the environment only if model/dataset repos require it (never hardcode it here).
set -uo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-${CHIRAIYA_ROOT:-$PWD/workspace}/hf_cache}"
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1

if [[ "${1:-}" == "--prepare-only" ]]; then
  shift
  exec uv run --no-project --python .venv/bin/python evaluation/prepare_benchmark.py --config evaluation/config.yaml "$@"
fi
uv run --no-project --python .venv/bin/python evaluation/evaluate.py --config evaluation/config.yaml "$@"
