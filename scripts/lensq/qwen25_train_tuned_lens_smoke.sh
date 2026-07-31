#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/share/home/tm902089733300000/a913520780/chengkang}"
MODEL_PATH="${MODEL_PATH:-$ROOT/huggingface_cache/hub/models--Qwen--Qwen2.5-7B-Instruct}"
TUNED_LENS_REPO="${TUNED_LENS_REPO:-$ROOT/tuned-lens}"
TUNED_LENS_OUTPUT="${TUNED_LENS_OUTPUT:-$ROOT/tuned_lens/qwen2.5-7b-instruct_wikitext2_50steps}"
TUNED_LENS_DATA_PATH="${TUNED_LENS_DATA_PATH:-}"
TUNED_LENS_NUM_STEPS="${TUNED_LENS_NUM_STEPS:-50}"
TUNED_LENS_TOKENS_PER_STEP="${TUNED_LENS_TOKENS_PER_STEP:-8192}"
TUNED_LENS_MAX_SEQ_LEN="${TUNED_LENS_MAX_SEQ_LEN:-512}"
TUNED_LENS_PER_GPU_BATCH_SIZE="${TUNED_LENS_PER_GPU_BATCH_SIZE:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/resolve_model_path.sh"
MODEL_PATH="$(resolve_model_path "$MODEL_PATH")"

export PYTHONPATH="$TUNED_LENS_REPO:${PYTHONPATH:-}"

echo "Using MODEL_PATH=$MODEL_PATH"

if [[ -n "$TUNED_LENS_DATA_PATH" ]]; then
  echo "Using local tuned-lens data: $TUNED_LENS_DATA_PATH"
  data_args=(--data.name "$TUNED_LENS_DATA_PATH")
else
  data_args=(--data.name Salesforce/wikitext wikitext-2-raw-v1 --split train)
fi

if [[ -f "$ROOT/LensQ/patches/tuned-lens-qwen2-model-surgery.patch" ]]; then
  (
    cd "$TUNED_LENS_REPO"
    if git apply --reverse --check "$ROOT/LensQ/patches/tuned-lens-qwen2-model-surgery.patch" >/dev/null 2>&1; then
      echo "Qwen2 tuned-lens patch is already applied."
    elif git apply --check "$ROOT/LensQ/patches/tuned-lens-qwen2-model-surgery.patch"; then
      git apply "$ROOT/LensQ/patches/tuned-lens-qwen2-model-surgery.patch"
    else
      echo "WARNING: Could not apply Qwen2 tuned-lens patch. Check tuned_lens/model_surgery.py."
    fi
  )
fi

python -m tuned_lens train \
  --model.name "$MODEL_PATH" \
  "${data_args[@]}" \
  --max_seq_len "$TUNED_LENS_MAX_SEQ_LEN" \
  --num_steps "$TUNED_LENS_NUM_STEPS" \
  --tokens_per_step "$TUNED_LENS_TOKENS_PER_STEP" \
  --per_gpu_batch_size "$TUNED_LENS_PER_GPU_BATCH_SIZE" \
  --output "$TUNED_LENS_OUTPUT"
