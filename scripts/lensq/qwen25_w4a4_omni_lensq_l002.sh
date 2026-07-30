#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/share/home/tm902089733300000/a913520780/chengkang}"
MODEL_PATH="${MODEL_PATH:-$ROOT/huggingface_cache/hub/models--Qwen--Qwen2.5-7B-Instruct}"
TUNED_LENS_REPO="${TUNED_LENS_REPO:-$ROOT/tuned-lens}"
TUNED_LENS_PATH="${TUNED_LENS_PATH:-$ROOT/tuned_lens/qwen2.5-7b-instruct_wikitext2_50steps}"
NET="${NET:-qwen2.5-7b-instruct}"
NSAMPLES="${NSAMPLES:-64}"
EPOCHS="${EPOCHS:-10}"
LENSQ_LAMBDA="${LENSQ_LAMBDA:-0.02}"
RUN_BASELINE="${RUN_BASELINE:-1}"
RUN_LENSQ="${RUN_LENSQ:-1}"

export PYTHONPATH="$TUNED_LENS_REPO:${PYTHONPATH:-}"

if [[ "$RUN_BASELINE" == "1" ]]; then
  python main.py \
    --model "$MODEL_PATH" \
    --net "$NET" \
    --calib_dataset wikitext2 \
    --nsamples "$NSAMPLES" \
    --epochs "$EPOCHS" \
    --wbits 4 --abits 4 \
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
    --lwc --let \
    --alpha 0.75 \
    --lensq \
    --lensq_lambda "$LENSQ_LAMBDA" \
    --lensq_tuned_lens_repo "$TUNED_LENS_REPO" \
    --lensq_tuned_lens_path "$TUNED_LENS_PATH" \
    --lensq_positions 64 \
    --eval_ppl \
    --ppl_datasets wikitext2 \
    --limit -1 \
    --attn_implementation eager \
    --output_dir "log/${NET}-w4a4-lensq-l${LENSQ_LAMBDA}-n${NSAMPLES}-e${EPOCHS}"
fi
