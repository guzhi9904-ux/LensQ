$ErrorActionPreference = "Stop"

$ModelPath = if ($env:MODEL_PATH) {
    $env:MODEL_PATH
} else {
    "E:\graduateStudent\LLM Compress\project\PTQ\RTN\assets\models\opt-1.3b"
}
$TunedLensRepo = if ($env:TUNED_LENS_REPO) {
    $env:TUNED_LENS_REPO
} else {
    "E:\graduateStudent\LLM Compress\project\tuned-lens"
}
$TunedLensPath = if ($env:TUNED_LENS_PATH) {
    $env:TUNED_LENS_PATH
} else {
    "log\tuned_lens\opt-1.3b_wikitext2_50steps"
}

$common = @(
    "main.py",
    "--model", $ModelPath,
    "--net", "opt-1.3b",
    "--calib_dataset", "wikitext2",
    "--nsamples", "64",
    "--epochs", "10",
    "--wbits", "4",
    "--abits", "4",
    "--lwc",
    "--let",
    "--alpha", "0.75",
    "--lensq",
    "--lensq_tuned_lens_repo", $TunedLensRepo,
    "--lensq_tuned_lens_path", $TunedLensPath,
    "--lensq_positions", "64",
    "--eval_ppl",
    "--ppl_datasets", "wikitext2",
    "--limit", "-1"
)

python @common `
    --lensq_lambda 0.02 `
    --lensq_start_layer 16 `
    --lensq_end_layer 22 `
    --lensq_loss full_kl `
    --output_dir log\opt-1.3b-w4a4-lensq-late16-22-fullkl-l002-n64-e10

python @common `
    --lensq_lambda 0.03 `
    --lensq_lambda_schedule linear `
    --lensq_lambda_min 0.005 `
    --lensq_lambda_power 1.0 `
    --lensq_start_layer 8 `
    --lensq_end_layer 22 `
    --lensq_loss full_kl `
    --output_dir log\opt-1.3b-w4a4-lensq-ramp8-22-fullkl-l003-min0005-n64-e10

python @common `
    --lensq_lambda 0.02 `
    --lensq_start_layer 16 `
    --lensq_end_layer 22 `
    --lensq_loss topk_ce `
    --lensq_topk 10 `
    --lensq_token_weight confidence `
    --output_dir log\opt-1.3b-w4a4-lensq-late16-22-topkce10-conf-l002-n64-e10
