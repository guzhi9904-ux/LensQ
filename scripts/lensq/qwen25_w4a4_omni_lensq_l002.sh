#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/share/home/tm902089733300000/a913520780/chengkang}"
MODEL_PATH="${MODEL_PATH:-$ROOT/huggingface_cache/hub/models--Qwen--Qwen2.5-7B-Instruct}"
TUNED_LENS_REPO="${TUNED_LENS_REPO:-$ROOT/tuned-lens}"
TUNED_LENS_PATH="${TUNED_LENS_PATH:-$ROOT/tuned_lens/qwen2.5-7b-instruct_wikitext2_50steps}"
NET="${NET:-qwen2.5-7b-instruct}"
MODEL_DTYPE="${MODEL_DTYPE:-bfloat16}"
NSAMPLES="${NSAMPLES:-64}"
EPOCHS="${EPOCHS:-10}"
LENSQ_LAMBDA="${LENSQ_LAMBDA:-0.02}"
LENSQ_LAMBDA_SCHEDULE="${LENSQ_LAMBDA_SCHEDULE:-constant}"
LENSQ_LAMBDA_MIN="${LENSQ_LAMBDA_MIN:-0.0}"
LENSQ_LAMBDA_POWER="${LENSQ_LAMBDA_POWER:-1.0}"
LENSQ_START_LAYER="${LENSQ_START_LAYER:-0}"
LENSQ_END_LAYER="${LENSQ_END_LAYER:--1}"
LENSQ_LOSS="${LENSQ_LOSS:-full_kl}"
LENSQ_TOPK="${LENSQ_TOPK:-10}"
LENSQ_TOKEN_WEIGHT="${LENSQ_TOKEN_WEIGHT:-none}"
LENSQ_TAG="${LENSQ_TAG:-l${LENSQ_LAMBDA}}"
RUN_BASELINE="${RUN_BASELINE:-1}"
RUN_LENSQ="${RUN_LENSQ:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/resolve_model_path.sh"
MODEL_PATH="$(resolve_model_path "$MODEL_PATH")"

export PYTHONPATH="$TUNED_LENS_REPO:${PYTHONPATH:-}"

echo "Using MODEL_PATH=$MODEL_PATH"
echo "Using MODEL_DTYPE=$MODEL_DTYPE"

if [[ "$RUN_BASELINE" == "1" ]]; then
  python main.py \
    --model "$MODEL_PATH" \
    --net "$NET" \
    --calib_dataset wikitext2 \
    --nsamples "$NSAMPLES" \
    --epochs "$EPOCHS" \
    --wbits 4 --abits 4 \
    --model_dtype "$MODEL_DTYPE" \
    --lwc --let \
    --alpha 0.75 \
    --eval_ppl \
    --ppl_datasets wikitext2 \
    --limit -1 \
    --attn_implementation eager \
    --output_dir "log/${NET}-w4a4-omniquant-wikitext2-n${NSAMPLES}-e${EPOCHS}"
fi

if [[ "$RUN_LENSQ" == "1" ]]; then
  python main.py \
    --model "$MODEL_PATH" \
    --net "$NET" \
    --calib_dataset wikitext2 \
    --nsamples "$NSAMPLES" \
    --epochs "$EPOCHS" \
    --wbits 4 --abits 4 \
    --model_dtype "$MODEL_DTYPE" \
    --lwc --let \
    --alpha 0.75 \
    --lensq \
    --lensq_lambda "$LENSQ_LAMBDA" \
    --lensq_lambda_schedule "$LENSQ_LAMBDA_SCHEDULE" \
    --lensq_lambda_min "$LENSQ_LAMBDA_MIN" \
    --lensq_lambda_power "$LENSQ_LAMBDA_POWER" \
    --lensq_start_layer "$LENSQ_START_LAYER" \
    --lensq_end_layer "$LENSQ_END_LAYER" \
    --lensq_loss "$LENSQ_LOSS" \
    --lensq_topk "$LENSQ_TOPK" \
    --lensq_token_weight "$LENSQ_TOKEN_WEIGHT" \
    --lensq_tuned_lens_repo "$TUNED_LENS_REPO" \
    --lensq_tuned_lens_path "$TUNED_LENS_PATH" \
    --lensq_positions 64 \
    --eval_ppl \
    --ppl_datasets wikitext2 \
    --limit -1 \
    --attn_implementation eager \
    --output_dir "log/${NET}-w4a4-lensq-${LENSQ_TAG}-n${NSAMPLES}-e${EPOCHS}"
fi
