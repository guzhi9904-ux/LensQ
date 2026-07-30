#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/share/home/tm902089733300000/a913520780/chengkang}"
MODEL_PATH="${MODEL_PATH:-$ROOT/huggingface_cache/hub/models--Qwen--Qwen2.5-7B-Instruct}"
TUNED_LENS_REPO="${TUNED_LENS_REPO:-$ROOT/tuned-lens}"
TUNED_LENS_OUTPUT="${TUNED_LENS_OUTPUT:-$ROOT/tuned_lens/qwen2.5-7b-instruct_wikitext2_50steps}"

export PYTHONPATH="$TUNED_LENS_REPO:${PYTHONPATH:-}"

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
  --data.name Salesforce/wikitext wikitext-2-raw-v1 \
  --data.split train \
  --num_steps 50 \
  --tokens_per_step 32768 \
  --dist.per_gpu_batch_size 1 \
  --output "$TUNED_LENS_OUTPUT"
