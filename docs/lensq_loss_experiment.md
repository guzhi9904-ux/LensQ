# LensQ auxiliary loss experiment

This experiment adds a frozen tuned-lens KL term to OmniQuant's block-wise MSE
reconstruction. It is disabled by default and only runs when `--lensq` or a
positive `--lensq_lambda` is passed.

## Loss

For transformer block `i`, OmniQuant already optimizes:

```text
MSE(h_fp_out_i, h_quant_out_i)
```

LensQ adds:

```text
lambda_i * KL(TL_{i+1}(h_fp_out_i) || TL_{i+1}(h_quant_out_i))
```

The `i+1` offset matches HuggingFace hidden-state indexing: block `0` output is
hidden-state boundary `1`. The final block is skipped because the tuned-lens
repository trains translators for `hidden_states[:-1]`, not the final hidden
state.

The tuned lens is frozen. Only OmniQuant's normal LWC/LET parameters are updated.
By default, `lambda_i` is the constant value passed through `--lensq_lambda`,
matching the first LensQ experiments. Passing `--lensq_lambda_schedule linear`
makes `lambda_i` grow with layer depth inside the selected
`--lensq_start_layer`/`--lensq_end_layer` range:

```text
lambda_i = lambda_min + (lambda_max - lambda_min) * depth_i ** power
```

where `lambda_max` is `--lensq_lambda`, `lambda_min` is
`--lensq_lambda_min`, and `power` is `--lensq_lambda_power`.

## First OPT-1.3B test

Use the preliminary FP OPT-1.3B tuned lens:

```text
log\tuned_lens\opt-1.3b_wikitext2_50steps
```

Start with the same quick W3A16 setting used for the stress diagnostic:

```powershell
python main.py `
  --model "E:\graduateStudent\LLM Compress\project\PTQ\RTN\assets\models\opt-1.3b" `
  --net opt-1.3b `
  --calib_dataset wikitext2 `
  --nsamples 64 `
  --epochs 10 `
  --wbits 3 --abits 16 `
  --lwc --let `
  --lensq `
  --lensq_lambda 0.05 `
  --lensq_tuned_lens_path log\tuned_lens\opt-1.3b_wikitext2_50steps `
  --lensq_positions 64 `
  --eval_ppl `
  --ppl_datasets wikitext2 `
  --limit -1 `
  --output_dir log\opt-1.3b-w3a16-lensq-l005-n64-e10
```

Recommended first sweep:

```text
lambda = 0.01, 0.05, 0.1
```

Keep all other settings fixed and compare against the same-budget OmniQuant
baseline:

```text
log\opt-1.3b-w3a16-omniquant-wikitext2-n64-e10
```

## Diagnostic after training

After a LensQ run finishes, reuse its `omni_parameters.pth` in the diagnostic:

```powershell
python scripts/lensq/lens_diagnostic.py `
  --model "E:\graduateStudent\LLM Compress\project\PTQ\RTN\assets\models\opt-1.3b" `
  --net opt-1.3b `
  --target omni `
  --resume "log\opt-1.3b-w3a16-lensq-l005-n64-e10\omni_parameters.pth" `
  --wbits 3 --abits 16 `
  --lwc --let `
  --calib_dataset wikitext2 `
  --calib_nsamples 64 `
  --diag_dataset wikitext2 `
  --diag_split test `
  --diag_samples 4 `
  --diag_seqlen 512 `
  --max_positions 128 `
  --tuned_lens_path log\tuned_lens\opt-1.3b_wikitext2_50steps `
  --output_dir log\lensq_diag\opt-1.3b\lensq_w3a16_l005_n64_e10_tuned50 `
  --plot
```

Useful success signals:

```text
PPL lower than same-budget OmniQuant
final KL lower than same-budget OmniQuant
layer avg tuned-KL lower than same-budget OmniQuant
hidden MSE similar, or only slightly worse
```

If tuned-KL improves but PPL worsens, the lens loss is probably too strong or the
50-step tuned lens is not reliable enough.

## Depth-aware lambda schedule

To keep early layers close to standard MSE reconstruction and strengthen the
prediction-level constraint in deeper layers, use the linear schedule. For
example, this ramps LensQ from `0` at block 8 to `0.1` at block 22:

```powershell
python main.py `
  --model "E:\graduateStudent\LLM Compress\project\PTQ\RTN\assets\models\opt-1.3b" `
  --net opt-1.3b `
  --calib_dataset wikitext2 `
  --nsamples 64 `
  --epochs 10 `
  --wbits 3 --abits 16 `
  --lwc --let `
  --lensq `
  --lensq_lambda 0.1 `
  --lensq_lambda_schedule linear `
  --lensq_lambda_min 0.0 `
  --lensq_lambda_power 1.0 `
  --lensq_start_layer 8 `
  --lensq_end_layer 22 `
  --lensq_tuned_lens_path log\tuned_lens\opt-1.3b_wikitext2_50steps `
  --lensq_positions 64 `
  --eval_ppl `
  --ppl_datasets wikitext2 `
  --limit -1 `
  --output_dir log\opt-1.3b-w3a16-lensq-ramp8-22-l010-n64-e10
```
