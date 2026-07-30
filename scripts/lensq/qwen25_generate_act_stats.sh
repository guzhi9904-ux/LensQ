#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/share/home/tm902089733300000/a913520780/chengkang}"
MODEL_PATH="${MODEL_PATH:-$ROOT/huggingface_cache/hub/models--Qwen--Qwen2.5-7B-Instruct}"
NET="${NET:-qwen2.5-7b-instruct}"

python generate_act_scale_shift.py \
  --model "$MODEL_PATH" \
  --net "$NET" \
  --calib_dataset wikitext2 \
  --num-samples 128 \
  --seq-len 2048 \
  --attn_implementation eager \
  --scales-output-path act_scales \
  --shifts-output-path act_shifts
