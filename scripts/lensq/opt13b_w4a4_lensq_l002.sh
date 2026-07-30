#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to the OPT-1.3B model path}"
: "${TUNED_LENS_PATH:?Set TUNED_LENS_PATH to the trained OPT-1.3B tuned lens path}"

RUN_BASELINE="${RUN_BASELINE:-1}"
RUN_LENSQ="${RUN_LENSQ:-1}"
TUNED_LENS_REPO="${TUNED_LENS_REPO:-../tuned-lens}"

if [[ "$RUN_BASELINE" == "1" ]]; then
  python main.py \
    --model "$MODEL_PATH" \
    --net opt-1.3b \
    --calib_dataset wikitext2 \
    --nsamples 64 \
    --epochs 10 \
    --wbits 4 --abits 4 \
    --lwc --let \
    --alpha 0.75 \
    --eval_ppl \
    --ppl_datasets wikitext2 \
    --limit -1 \
    --output_dir log/opt-1.3b-w4a4-omniquant-wikitext2-n64-e10
fi

if [[ "$RUN_LENSQ" == "1" ]]; then
  python main.py \
    --model "$MODEL_PATH" \
    --net opt-1.3b \
    --calib_dataset wikitext2 \
    --nsamples 64 \
    --epochs 10 \
    --wbits 4 --abits 4 \
    --lwc --let \
    --alpha 0.75 \
    --lensq \
    --lensq_lambda 0.02 \
    --lensq_tuned_lens_repo "$TUNED_LENS_REPO" \
    --lensq_tuned_lens_path "$TUNED_LENS_PATH" \
    --lensq_positions 64 \
    --eval_ppl \
    --ppl_datasets wikitext2 \
    --limit -1 \
    --output_dir log/opt-1.3b-w4a4-lensq-l002-n64-e10
fi
