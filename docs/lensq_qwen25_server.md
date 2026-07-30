# Qwen2.5-7B-Instruct LensQ server notes

Target server layout:

```bash
ROOT=/share/home/tm902089733300000/a913520780/chengkang
MODEL_PATH=$ROOT/huggingface_cache/hub/models--Qwen--Qwen2.5-7B-Instruct
LENSQ_REPO=$ROOT/LensQ
TUNED_LENS_REPO=$ROOT/tuned-lens
NET=qwen2.5-7b-instruct
```

The Qwen2.5 model path above is the HuggingFace cache directory provided by the
server. `LensQ` is this OmniQuant-derived repo. `tuned-lens` remains a separate
checkout because it is a separate upstream project.

## 1. Patch tuned-lens for Qwen2

The local tuned-lens version must recognize `Qwen2Model` when finding the final
norm and transformer layers:

```bash
cd $TUNED_LENS_REPO
git apply $LENSQ_REPO/patches/tuned-lens-qwen2-model-surgery.patch
export PYTHONPATH="$TUNED_LENS_REPO:$PYTHONPATH"
```

If the patch is already applied, `git apply` will fail with "patch does not
apply"; that is fine.

## 2. Train a Qwen2.5 tuned lens smoke

This is only a smoke lens. For paper-quality evidence, train longer and keep the
FP Qwen2.5 lens fixed for every FP/quantized comparison.

```bash
cd $LENSQ_REPO
bash scripts/lensq/qwen25_train_tuned_lens_smoke.sh
```

Default output:

```bash
$ROOT/tuned_lens/qwen2.5-7b-instruct_wikitext2_50steps
```

The important part is that the lens is trained from the same FP
`Qwen2.5-7B-Instruct` model that will be used for all quantized comparisons.

## 3. Generate LET activation statistics

W4A4 with `--let` needs activation scale/shift files whose name matches
`--net`.

```bash
cd $LENSQ_REPO
bash scripts/lensq/qwen25_generate_act_stats.sh
```

Expected files:

```bash
act_scales/qwen2.5-7b-instruct.pt
act_shifts/qwen2.5-7b-instruct.pt
```

## 4. Run Qwen2.5 W4A4 baseline and LensQ

Small default run:

```bash
cd $LENSQ_REPO
bash scripts/lensq/qwen25_w4a4_omni_lensq_l002.sh
```

Defaults:

```bash
NSAMPLES=64
EPOCHS=10
LENSQ_LAMBDA=0.02
```

You can run only one side:

```bash
RUN_BASELINE=1 RUN_LENSQ=0 bash scripts/lensq/qwen25_w4a4_omni_lensq_l002.sh
RUN_BASELINE=0 RUN_LENSQ=1 bash scripts/lensq/qwen25_w4a4_omni_lensq_l002.sh
```

## 5. Run trajectory diagnostics

After both `omni_parameters.pth` files exist:

```bash
bash scripts/lensq/qwen25_w4a4_trajectory_diag.sh
```

The script writes:

```bash
log/lensq_diag/qwen2.5-7b-instruct/omni_w4a4_lwc_let_n64_e10_traj
log/lensq_diag/qwen2.5-7b-instruct/lensq_w4a4_l0.02_n64_e10_traj
log/lensq_diag/qwen2.5-7b-instruct/w4a4_trajectory_compare.csv
```

Main signals to inspect:

- `top10_drop_count`: FP top-1 token dropped out of quantized top-10 trajectory.
- `top10_drop_ce_delta`: whether those drops are harmful for final CE.
- `drop_le_12/drop_le_16/drop_le_20`: whether first drops are delayed.
- `late_rank_19_23` and `late_kl_19_23`: late-layer trajectory drift.

The goal is not to claim the current LensQ loss is final. The goal is to test
whether a trajectory-aware objective can reduce harmful trajectory drift under a
stronger Qwen2.5 W4A4 perturbation.

## 6. Targeted LensQ variants

The first all-layer LensQ run is only a smoke test. The more relevant variants
focus the loss on mid/late layers where trajectory diagnostics usually show the
largest harmful drift:

```bash
cd $LENSQ_REPO
bash scripts/lensq/qwen25_w4a4_lensq_targeted_sweep.sh
```

This runs:

```bash
# late-only full-vocab KL
layers 18-26, lambda=0.02

# depth ramp full-vocab KL
layers 10-26, lambda 0.005 -> 0.03

# late-only confidence-weighted top-k CE
layers 18-26, lambda=0.02, topk=10
```

To run only the confidence-weighted top-k variant:

```bash
RUN_BASELINE=0 \
RUN_LENSQ=1 \
LENSQ_LAMBDA=0.02 \
LENSQ_START_LAYER=18 \
LENSQ_END_LAYER=26 \
LENSQ_LOSS=topk_ce \
LENSQ_TOPK=10 \
LENSQ_TOKEN_WEIGHT=confidence \
LENSQ_TAG=late18-26-topkce10-conf-l002 \
bash scripts/lensq/qwen25_w4a4_omni_lensq_l002.sh
```

Then diagnose that run:

```bash
RUN_OMNI_DIAG=0 \
RUN_LENSQ_DIAG=1 \
LENSQ_TAG=late18-26-topkce10-conf-l002 \
bash scripts/lensq/qwen25_w4a4_trajectory_diag.sh
```
