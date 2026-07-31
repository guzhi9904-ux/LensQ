#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/share/home/tm902089733300000/a913520780/chengkang}"
MODEL_PATH="${MODEL_PATH:-$ROOT/huggingface_cache/hub/models--Qwen--Qwen2.5-7B-Instruct}"
NET="${NET:-qwen2.5-7b-instruct}"
MODEL_DTYPE="${MODEL_DTYPE:-bfloat16}"
OMNIQUANT_WIKITEXT2_TRAIN_JSONL="${OMNIQUANT_WIKITEXT2_TRAIN_JSONL:-$ROOT/data/wikitext2_train_tuned_lens.jsonl}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/resolve_model_path.sh"
MODEL_PATH="$(resolve_model_path "$MODEL_PATH")"

export OMNIQUANT_WIKITEXT2_TRAIN_JSONL
export OMNIQUANT_WIKITEXT2_ALLOW_TRAIN_AS_TEST=1

echo "Using MODEL_PATH=$MODEL_PATH"
echo "Using MODEL_DTYPE=$MODEL_DTYPE"
echo "Using OMNIQUANT_WIKITEXT2_TRAIN_JSONL=$OMNIQUANT_WIKITEXT2_TRAIN_JSONL"

python generate_act_scale_shift.py \
  --model "$MODEL_PATH" \
  --net "$NET" \
  --calib_dataset wikitext2 \
  --num-samples 128 \
  --seq-len 2048 \
  --model_dtype "$MODEL_DTYPE" \
  --attn_implementation eager \
  --scales-output-path act_scales \
  --shifts-output-path act_shifts
