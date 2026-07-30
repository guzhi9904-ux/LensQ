# LensQ server runbook

This repo keeps the original OmniQuant flow available and adds two opt-in LensQ
pieces:

- `--lensq`: a frozen tuned-lens KL auxiliary loss during OmniQuant block
  reconstruction.
- `scripts/lensq/lens_diagnostic.py`: FP-vs-target trajectory diagnostics with
  optional per-token first-divergence records.

No LensQ code runs unless the corresponding flags are passed.

## Prepare dependencies

From the OmniQuant checkout:

```bash
cd /path/to/LensQ
```

Make the local tuned-lens package importable. Either install it or point the
commands to a sibling checkout:

```bash
export TUNED_LENS_REPO=/path/to/tuned-lens
export PYTHONPATH="$TUNED_LENS_REPO:$PYTHONPATH"
```

The tested local tuned-lens code path expects a torchdata version with
`dataloader2`, for example:

```bash
pip install torchdata==0.7.1
```

Set model and lens paths once:

```bash
export MODEL_PATH=/path/to/opt-1.3b
export TUNED_LENS_PATH=/path/to/opt-1.3b_wikitext2_50steps
```

The 50-step lens is only a smoke lens. For paper-grade evidence, train or use a
stronger FP tuned lens and keep it frozen for all quantized targets.

## Baseline W4A4 OmniQuant

This is a small OPT-1.3B W4A4 run used to test whether activation quantization
causes stronger trajectory drift:

```bash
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
```

## LensQ W4A4 smoke

This checks whether a trajectory-aware auxiliary loss can affect harmful
trajectory drift under W4A4. It is not the final method design.

```bash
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
```

For a mid-late-only variant, add:

```bash
--lensq_start_layer 12 --lensq_end_layer 22
```

## Trajectory diagnostic

Run the diagnostic on the baseline OmniQuant parameters:

```bash
python scripts/lensq/lens_diagnostic.py \
  --model "$MODEL_PATH" \
  --net opt-1.3b \
  --target omni \
  --resume log/opt-1.3b-w4a4-omniquant-wikitext2-n64-e10/omni_parameters.pth \
  --wbits 4 --abits 4 \
  --lwc --let \
  --alpha 0.75 \
  --calib_dataset wikitext2 \
  --calib_nsamples 64 \
  --diag_dataset wikitext2 \
  --diag_split test \
  --diag_samples 4 \
  --diag_seqlen 512 \
  --max_positions 128 \
  --topk 10 \
  --tuned_lens_repo "$TUNED_LENS_REPO" \
  --tuned_lens_path "$TUNED_LENS_PATH" \
  --save_trajectories \
  --trajectory_lens tuned \
  --trajectory_topk 10 \
  --trajectory_kl_threshold 0.5 \
  --trajectory_max_records 128 \
  --output_dir log/lensq_diag/opt-1.3b/omni_w4a4_lwc_let_n64_e10_traj_tuned50 \
  --plot
```

Run the same diagnostic on the LensQ parameters by changing only `--resume` and
`--output_dir`:

```bash
python scripts/lensq/lens_diagnostic.py \
  --model "$MODEL_PATH" \
  --net opt-1.3b \
  --target omni \
  --resume log/opt-1.3b-w4a4-lensq-l002-n64-e10/omni_parameters.pth \
  --wbits 4 --abits 4 \
  --lwc --let \
  --alpha 0.75 \
  --calib_dataset wikitext2 \
  --calib_nsamples 64 \
  --diag_dataset wikitext2 \
  --diag_split test \
  --diag_samples 4 \
  --diag_seqlen 512 \
  --max_positions 128 \
  --topk 10 \
  --tuned_lens_repo "$TUNED_LENS_REPO" \
  --tuned_lens_path "$TUNED_LENS_PATH" \
  --save_trajectories \
  --trajectory_lens tuned \
  --trajectory_topk 10 \
  --trajectory_kl_threshold 0.5 \
  --trajectory_max_records 128 \
  --output_dir log/lensq_diag/opt-1.3b/lensq_w4a4_l002_n64_e10_traj_tuned50 \
  --plot
```

Important outputs:

- `summary.json`: layer-wise MSE/KL/CE plus final-logit metrics.
- `trajectory_summary.json`: first-divergence and harmful-drop statistics.
- `trajectory_first_divergence.csv`: per sampled token first-drop layer.
- `trajectory_records.jsonl`: saved full token trajectories for case studies.
- `trajectory_top1_agreement.png`: quick top-1 agreement heatmap.

## Summarize runs

Use the summary helper to compare several diagnostic directories:

```bash
python scripts/lensq/summarize_trajectory.py \
  --run W3A16=log/lensq_diag/opt-1.3b/omni_w3a16_lwc_let_n64_e10_traj_tuned50 \
  --run W4A4=log/lensq_diag/opt-1.3b/omni_w4a4_lwc_let_n64_e10_traj_tuned50 \
  --run LensQ-W4A4=log/lensq_diag/opt-1.3b/lensq_w4a4_l002_n64_e10_traj_tuned50 \
  --output_csv log/lensq_diag/opt-1.3b/trajectory_compare.csv
```

Primary signals:

- `top10_drop_count` and `top10_drop_rate`: how often the FP top-1 token drops
  out of the quantized top-10 trajectory.
- `top10_drop_ce_delta`: whether these drops are harmful for final CE.
- `drop_le_12`, `drop_le_16`, `drop_le_20`: whether first drops are delayed.
- `late_rank_19_23` and `late_kl_19_23`: late-layer trajectory drift.

The current method-design question is not whether this smoke LensQ setting is
optimal. It is whether trajectory-aware objectives can reduce harmful drift
under stronger activation quantization.
