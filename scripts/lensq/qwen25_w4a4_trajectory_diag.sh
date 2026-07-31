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
LENSQ_TAG="${LENSQ_TAG:-l${LENSQ_LAMBDA}}"
RUN_OMNI_DIAG="${RUN_OMNI_DIAG:-1}"
RUN_LENSQ_DIAG="${RUN_LENSQ_DIAG:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/resolve_model_path.sh"
MODEL_PATH="$(resolve_model_path "$MODEL_PATH")"

export PYTHONPATH="$TUNED_LENS_REPO:${PYTHONPATH:-}"

echo "Using MODEL_PATH=$MODEL_PATH"
echo "Using MODEL_DTYPE=$MODEL_DTYPE"

common_args=(
  --model "$MODEL_PATH"
  --net "$NET"
  --target omni
  --wbits 4 --abits 4
  --model_dtype "$MODEL_DTYPE"
  --lwc --let
  --alpha 0.75
  --calib_dataset wikitext2
  --calib_nsamples "$NSAMPLES"
  --diag_dataset wikitext2
  --diag_split test
  --diag_samples 4
  --diag_seqlen 512
  --max_positions 128
  --topk 10
  --tuned_lens_repo "$TUNED_LENS_REPO"
  --tuned_lens_path "$TUNED_LENS_PATH"
  --save_trajectories
  --trajectory_lens tuned
  --trajectory_topk 10
  --trajectory_kl_threshold 0.5
  --trajectory_max_records 128
  --attn_implementation eager
  --plot
)

if [[ "$RUN_OMNI_DIAG" == "1" ]]; then
  python scripts/lensq/lens_diagnostic.py \
    "${common_args[@]}" \
    --resume "log/${NET}-w4a4-omniquant-wikitext2-n${NSAMPLES}-e${EPOCHS}/omni_parameters.pth" \
    --output_dir "log/lensq_diag/${NET}/omni_w4a4_lwc_let_n${NSAMPLES}_e${EPOCHS}_traj"
fi

if [[ "$RUN_LENSQ_DIAG" == "1" ]]; then
  python scripts/lensq/lens_diagnostic.py \
    "${common_args[@]}" \
    --resume "log/${NET}-w4a4-lensq-${LENSQ_TAG}-n${NSAMPLES}-e${EPOCHS}/omni_parameters.pth" \
    --output_dir "log/lensq_diag/${NET}/lensq_w4a4_${LENSQ_TAG}_n${NSAMPLES}_e${EPOCHS}_traj"
fi

python scripts/lensq/summarize_trajectory.py \
  --run Omni-W4A4="log/lensq_diag/${NET}/omni_w4a4_lwc_let_n${NSAMPLES}_e${EPOCHS}_traj" \
  --run LensQ-W4A4="log/lensq_diag/${NET}/lensq_w4a4_${LENSQ_TAG}_n${NSAMPLES}_e${EPOCHS}_traj" \
  --output_csv "log/lensq_diag/${NET}/w4a4_trajectory_compare.csv"
