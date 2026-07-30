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

`--lensq_loss full_kl` preserves the original LensQ implementation:

```text
KL(full_vocab_teacher || full_vocab_student)
```

`--lensq_loss topk_kl` restricts the predictive constraint to the FP tuned-lens
top-k tokens at that layer:

```text
KL(topk_teacher || topk_student), where top-k comes from TL_{i+1}(h_fp_out_i)
```

This is useful when the goal is to protect the important prediction trajectory
instead of matching the full low-probability tail of the vocabulary.

`--lensq_loss topk_ce` uses the same FP top-k teacher distribution, but compares
it against the student's full-vocabulary probabilities. This is more directly
aimed at preventing FP top-k tokens from being pushed down by outside tokens.

`--lensq_token_weight confidence` weights token positions by the FP tuned-lens
confidence:

```text
confidence = clamp(1 - entropy(TL_fp) / log(vocab), floor, 1) ** power
```

The weighted loss is normalized by the sum of token weights, so `lambda_i` keeps
roughly the same scale while high-confidence positions receive more influence.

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

## Targeted W4A4 designs

After the first W4A4 all-layer test, the next variants focus LensQ on the layers
where the diagnostic showed most harmful trajectory drift.

Recommended OPT-1.3B local sweep:

```powershell
.\scripts\lensq\opt13b_w4a4_lensq_targeted.ps1
```

It runs:

```text
late-only full KL:
  layers 16-22, lambda=0.02

ramp full KL:
  layers 8-22, lambda grows from 0.005 to 0.03

late-only confidence-weighted top-k CE:
  layers 16-22, lambda=0.02, topk=10, token_weight=confidence
```

After these runs finish, diagnose and summarize them with:

```powershell
.\scripts\lensq\opt13b_w4a4_lensq_targeted_diag.ps1
```

For Qwen2.5 server experiments:

```bash
bash scripts/lensq/qwen25_w4a4_lensq_targeted_sweep.sh
```

The Qwen2.5 sweep uses proportionally later ranges: late-only is layers 18-26,
and the ramp variant is layers 10-26.

Or run one targeted configuration through the single-run script:

```bash
RUN_BASELINE=0 \
LENSQ_LAMBDA=0.02 \
LENSQ_START_LAYER=18 \
LENSQ_END_LAYER=26 \
LENSQ_LOSS=topk_ce \
LENSQ_TOPK=10 \
LENSQ_TOKEN_WEIGHT=confidence \
LENSQ_TAG=late18-26-topkce10-conf-l002 \
bash scripts/lensq/qwen25_w4a4_omni_lensq_l002.sh
```

Run the matching Qwen trajectory diagnostic with the same tag:

```bash
RUN_OMNI_DIAG=0 \
LENSQ_TAG=late18-26-topkce10-conf-l002 \
bash scripts/lensq/qwen25_w4a4_trajectory_diag.sh
```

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
