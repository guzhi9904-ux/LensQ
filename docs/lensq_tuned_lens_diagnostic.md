# LensQ tuned-lens diagnostic

This note describes the first diagnostic step before changing the OmniQuant
training loss. The goal is to test whether hidden-state MSE reconstruction
misses token-predictive distribution drift.

## What the diagnostic measures

Run the same diagnostic samples through:

- the original FP model
- an RTN W4A16 target
- an OmniQuant W4A16 target loaded from saved `omni_parameters.pth`

For each tuned-lens layer boundary, `scripts/lensq/lens_diagnostic.py` reports:

- `hidden_mse`: MSE between FP and target hidden states
- `{logit,tuned}_kl_fp_to_target`: KL between FP and target lens distributions
- `{logit,tuned}_ce_fp` and `{logit,tuned}_ce_target`: next-token CE through the lens
- `{logit,tuned}_entropy_fp` and `{logit,tuned}_entropy_target`
- `{logit,tuned}_top10_overlap`

It also reports `final_*` metrics on the normal final logits. Final logits are
an end-to-end sanity check; lens metrics are the layer-wise diagnostic.

Passing `--save_trajectories` additionally records per-token trajectory drift:

- `trajectory_summary.json`: first-divergence histograms and CE groups
- `trajectory_first_divergence.csv`: one row per sampled token
- `trajectory_layer_stats.csv`: top-1 agreement, top-k keep rate, rank, KL
- `trajectory_records.jsonl`: saved full layer-by-layer token predictions
- `trajectory_top1_agreement.png`: top-1 agreement heatmap when `--plot` is used

The most useful robust trajectory signal is usually not top-1 divergence alone.
Use `FP top-1 in target top-k`, `FP top-1 rank in target`, and the final CE gap
between dropped and non-dropped tokens to decide whether trajectory drift is
harmful.

Layer indexing follows the tuned-lens repository convention:

- layer `0` is the embedding output before block 0
- layer `k` is the boundary after `k` transformer blocks
- the final block output is covered by `final_*` metrics

## RTN diagnostic

Example for a local OPT-1.3B model:

```powershell
python scripts/lensq/lens_diagnostic.py `
  --model "E:\graduateStudent\LLM Compress\project\PTQ\RTN\assets\models\opt-1.3b" `
  --net opt-1.3b `
  --target rtn `
  --wbits 4 --abits 16 `
  --calib_dataset wikitext2 `
  --calib_nsamples 128 `
  --diag_dataset wikitext2 `
  --diag_split test `
  --diag_samples 4 `
  --diag_seqlen 512 `
  --max_positions 128 `
  --output_dir log\lensq_diag\opt-1.3b\rtn_w4a16 `
  --plot
```

## OmniQuant diagnostic

Use the same quantization flags that produced the saved parameters. For example,
if the OmniQuant run used LWC and LET:

```powershell
python scripts/lensq/lens_diagnostic.py `
  --model "E:\graduateStudent\LLM Compress\project\PTQ\RTN\assets\models\opt-1.3b" `
  --net opt-1.3b `
  --target omni `
  --resume "log\opt-1.3b-w4a16-omniquant-wikitext2\omni_parameters.pth" `
  --wbits 4 --abits 16 `
  --lwc --let `
  --calib_dataset wikitext2 `
  --calib_nsamples 128 `
  --diag_dataset wikitext2 `
  --diag_split test `
  --diag_samples 4 `
  --diag_seqlen 512 `
  --max_positions 128 `
  --output_dir log\lensq_diag\opt-1.3b\omni_w4a16_lwc_let `
  --plot
```

If the saved OmniQuant parameters were LWC-only, remove `--let`.

## Adding a trained tuned lens

Without `--tuned_lens_path`, the diagnostic runs logit lens only. After training
a lens on the FP model, pass the saved lens directory:

```powershell
python scripts/lensq/lens_diagnostic.py `
  --model "E:\graduateStudent\LLM Compress\project\PTQ\RTN\assets\models\opt-1.3b" `
  --net opt-1.3b `
  --target rtn `
  --wbits 4 --abits 16 `
  --tuned_lens_path "log\tuned_lens\opt-1.3b" `
  --output_dir log\lensq_diag\opt-1.3b\rtn_w4a16_tuned
```

To save first-divergence records, add:

```powershell
  --save_trajectories `
  --trajectory_lens tuned `
  --trajectory_topk 10 `
  --trajectory_kl_threshold 0.5 `
  --trajectory_max_records 128
```

One lightweight tuned-lens training command for pipeline validation is:

```powershell
$env:PYTHONPATH = "E:\graduateStudent\LLM Compress\project\tuned-lens;$env:PYTHONPATH"
python -m tuned_lens train `
  --model.name "E:\graduateStudent\LLM Compress\project\PTQ\RTN\assets\models\opt-1.3b" `
  --model.precision float16 `
  --data.name Salesforce/wikitext wikitext-2-raw-v1 `
  --data.split train `
  --data.max_seq_len 512 `
  --num_steps 50 `
  --tokens_per_step 32768 `
  --dist.per_gpu_batch_size 1 `
  --output log\tuned_lens\opt-1.3b
```

For real evidence, train the lens on data that is separate from the diagnostic
eval samples and keep the trained FP lens frozen when reading RTN/OmniQuant
hidden states.

## Reading the result

The strongest signal for LensQ is:

```text
hidden_mse is small, but tuned_kl_fp_to_target is large.
```

This means MSE reconstruction preserved vector closeness but not the predictive
token distribution. Another useful signal is:

```text
OmniQuant hidden_mse drops relative to RTN, but tuned_kl_fp_to_target does not.
```

That would motivate adding a frozen lens-KL term to the block reconstruction
loss in a later experiment.
