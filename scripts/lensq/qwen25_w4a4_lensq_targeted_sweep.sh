#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/share/home/tm902089733300000/a913520780/chengkang}"
MODEL_PATH="${MODEL_PATH:-$ROOT/huggingface_cache/hub/models--Qwen--Qwen2.5-7B-Instruct}"
TUNED_LENS_REPO="${TUNED_LENS_REPO:-$ROOT/tuned-lens}"
TUNED_LENS_PATH="${TUNED_LENS_PATH:-$ROOT/tuned_lens/qwen2.5-7b-instruct_wikitext2_50steps}"
NET="${NET:-qwen2.5-7b-instruct}"
NSAMPLES="${NSAMPLES:-64}"
EPOCHS="${EPOCHS:-10}"

export PYTHONPATH="$TUNED_LENS_REPO:${PYTHONPATH:-}"

run_lensq() {
  local output_dir="$1"
  shift
  python main.py \
    --model "$MODEL_PATH" \
    --net "$NET" \
    --calib_dataset wikitext2 \
    --nsamples "$NSAMPLES" \
    --epochs "$EPOCHS" \
    --wbits 4 --abits 4 \
    --lwc --let \
    --alpha 0.75 \
    --lensq \
    --lensq_tuned_lens_repo "$TUNED_LENS_REPO" \
    --lensq_tuned_lens_path "$TUNED_LENS_PATH" \
    --lensq_positions 64 \
    --eval_ppl \
    --ppl_datasets wikitext2 \
    --limit -1 \
    --attn_implementation eager \
    "$@" \
    --output_dir "$output_dir"
}

run_lensq "log/${NET}-w4a4-lensq-late18-26-fullkl-l002-n${NSAMPLES}-e${EPOCHS}" \
  --lensq_lambda 0.02 \
  --lensq_start_layer 18 \
  --lensq_end_layer 26 \
  --lensq_loss full_kl

run_lensq "log/${NET}-w4a4-lensq-ramp10-26-fullkl-l003-min0005-n${NSAMPLES}-e${EPOCHS}" \
  --lensq_lambda 0.03 \
  --lensq_lambda_schedule linear \
  --lensq_lambda_min 0.005 \
  --lensq_lambda_power 1.0 \
  --lensq_start_layer 10 \
  --lensq_end_layer 26 \
  --lensq_loss full_kl

run_lensq "log/${NET}-w4a4-lensq-late18-26-topkce10-conf-l002-n${NSAMPLES}-e${EPOCHS}" \
  --lensq_lambda 0.02 \
  --lensq_start_layer 18 \
  --lensq_end_layer 26 \
  --lensq_loss topk_ce \
  --lensq_topk 10 \
  --lensq_token_weight confidence
