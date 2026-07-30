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
    "scripts\lensq\lens_diagnostic.py",
    "--model", $ModelPath,
    "--net", "opt-1.3b",
    "--target", "omni",
    "--wbits", "4",
    "--abits", "4",
    "--lwc",
    "--let",
    "--alpha", "0.75",
    "--calib_dataset", "wikitext2",
    "--calib_nsamples", "64",
    "--diag_dataset", "wikitext2",
    "--diag_split", "test",
    "--diag_samples", "4",
    "--diag_seqlen", "512",
    "--max_positions", "128",
    "--topk", "10",
    "--tuned_lens_repo", $TunedLensRepo,
    "--tuned_lens_path", $TunedLensPath,
    "--save_trajectories",
    "--trajectory_lens", "tuned",
    "--trajectory_topk", "10",
    "--trajectory_kl_threshold", "0.5",
    "--trajectory_max_records", "128",
    "--plot"
)

$runs = @(
    @{
        Name = "Omni-W4A4"
        Resume = "log\opt-1.3b-w4a4-omniquant-wikitext2-n64-e10\omni_parameters.pth"
        Out = "log\lensq_diag\opt-1.3b\omni_w4a4_lwc_let_n64_e10_traj_tuned50"
    },
    @{
        Name = "LateFullKL"
        Resume = "log\opt-1.3b-w4a4-lensq-late16-22-fullkl-l002-n64-e10\omni_parameters.pth"
        Out = "log\lensq_diag\opt-1.3b\lensq_w4a4_late16_22_fullkl_l002_n64_e10_traj_tuned50"
    },
    @{
        Name = "RampFullKL"
        Resume = "log\opt-1.3b-w4a4-lensq-ramp8-22-fullkl-l003-min0005-n64-e10\omni_parameters.pth"
        Out = "log\lensq_diag\opt-1.3b\lensq_w4a4_ramp8_22_fullkl_l003_min0005_n64_e10_traj_tuned50"
    },
    @{
        Name = "TopKCEConf"
        Resume = "log\opt-1.3b-w4a4-lensq-late16-22-topkce10-conf-l002-n64-e10\omni_parameters.pth"
        Out = "log\lensq_diag\opt-1.3b\lensq_w4a4_late16_22_topkce10_conf_l002_n64_e10_traj_tuned50"
    }
)

$summaryArgs = @("scripts\lensq\summarize_trajectory.py")
foreach ($run in $runs) {
    if (-not (Test-Path $run.Resume)) {
        Write-Host "Skip $($run.Name): missing $($run.Resume)"
        continue
    }
    python @common --resume ($run.Resume) --output_dir ($run.Out)
    $summaryArgs += @("--run", "$($run.Name)=$($run.Out)")
}

if ($summaryArgs.Count -gt 1) {
    python @summaryArgs --output_csv log\lensq_diag\opt-1.3b\w4a4_targeted_trajectory_compare.csv
}
