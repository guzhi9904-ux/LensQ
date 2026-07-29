$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$ModelPath = Resolve-Path (Join-Path $RepoRoot "..\PTQ\RTN\assets\models\opt-125m")
$RunStamp = Get-Date -Format "yyyyMMdd-HHmmss"
$FpDir = Join-Path $RepoRoot "log\lensq-opt-125m-fp-ppl-$RunStamp"
$RtnDir = Join-Path $RepoRoot "log\lensq-opt-125m-rtn-w4a16-$RunStamp"
$OutputDir = Join-Path $RepoRoot "log\lensq-opt-125m-smoke-w4a16-lwc-$RunStamp"
$ResumeDir = Join-Path $RepoRoot "log\lensq-opt-125m-smoke-w4a16-lwc-resume-$RunStamp"
$OmniParams = Join-Path $OutputDir "omni_parameters.pth"

Set-Location $RepoRoot

$env:CUDA_VISIBLE_DEVICES = if ($env:CUDA_VISIBLE_DEVICES) { $env:CUDA_VISIBLE_DEVICES } else { "0" }
$env:PYTHONIOENCODING = "utf-8"

Write-Host "Running FP OPT-125M PPL baseline..."
python main.py `
  --model "$ModelPath" `
  --net opt-125m `
  --epochs 0 `
  --wbits 16 `
  --abits 16 `
  --deactive_amp `
  --eval_ppl `
  --ppl_datasets wikitext2 `
  --limit 4 `
  --output_dir "$FpDir"

if ($LASTEXITCODE -ne 0) {
  throw "FP PPL baseline failed with exit code $LASTEXITCODE"
}

python scripts/lensq/check_smoke_run.py `
  --log-dir "$FpDir" `
  --summary "$FpDir\summary.json"

Write-Host "Running naive/RTN W4A16 OPT-125M PPL baseline..."
python main.py `
  --model "$ModelPath" `
  --net opt-125m `
  --calib_dataset wikitext2 `
  --nsamples 8 `
  --epochs 0 `
  --wbits 4 `
  --abits 16 `
  --deactive_amp `
  --eval_ppl `
  --ppl_datasets wikitext2 `
  --limit 4 `
  --output_dir "$RtnDir"

if ($LASTEXITCODE -ne 0) {
  throw "Naive/RTN W4A16 baseline failed with exit code $LASTEXITCODE"
}

python scripts/lensq/check_smoke_run.py `
  --log-dir "$RtnDir" `
  --summary "$RtnDir\summary.json"

Write-Host "Running OmniQuant W4A16/LWC smoke on OPT-125M..."
python main.py `
  --model "$ModelPath" `
  --net opt-125m `
  --calib_dataset wikitext2 `
  --nsamples 8 `
  --epochs 3 `
  --wbits 4 `
  --abits 16 `
  --lwc `
  --deactive_amp `
  --eval_ppl `
  --ppl_datasets wikitext2 `
  --limit 4 `
  --output_dir "$OutputDir"

if ($LASTEXITCODE -ne 0) {
  throw "OmniQuant smoke training failed with exit code $LASTEXITCODE"
}

if (!(Test-Path $OmniParams)) {
  throw "Expected OmniQuant parameter checkpoint was not created: $OmniParams"
}

python scripts/lensq/check_smoke_run.py `
  --log-dir "$OutputDir" `
  --expect-params "$OmniParams" `
  --summary "$OutputDir\summary.json"

Write-Host "Checking that saved omni_parameters.pth can be reused with --resume..."
python main.py `
  --model "$ModelPath" `
  --net opt-125m `
  --calib_dataset wikitext2 `
  --nsamples 8 `
  --epochs 0 `
  --wbits 4 `
  --abits 16 `
  --lwc `
  --deactive_amp `
  --resume "$OmniParams" `
  --eval_ppl `
  --ppl_datasets wikitext2 `
  --limit 4 `
  --output_dir "$ResumeDir"

if ($LASTEXITCODE -ne 0) {
  throw "OmniQuant resume smoke failed with exit code $LASTEXITCODE"
}

python scripts/lensq/check_smoke_run.py `
  --log-dir "$ResumeDir" `
  --summary "$ResumeDir\summary.json"

$fpSummary = Get-Content "$FpDir\summary.json" | ConvertFrom-Json
$rtnSummary = Get-Content "$RtnDir\summary.json" | ConvertFrom-Json
$omniSummary = Get-Content "$ResumeDir\summary.json" | ConvertFrom-Json
$comparison = [ordered]@{
  model = "opt-125m"
  dataset = "wikitext2"
  eval_chunks = 5
  fp_ppl = $fpSummary.ppl.wikitext2
  rtn_w4a16_ppl = $rtnSummary.ppl.wikitext2
  omni_w4a16_lwc_resume_ppl = $omniSummary.ppl.wikitext2
  omni_minus_rtn = $omniSummary.ppl.wikitext2 - $rtnSummary.ppl.wikitext2
  train_summary = Join-Path $OutputDir "summary.json"
  resume_summary = Join-Path $ResumeDir "summary.json"
}
$comparison | ConvertTo-Json | Set-Content -Encoding utf8 "$OutputDir\comparison.json"

Write-Host "PPL comparison:"
$comparison | ConvertTo-Json
Write-Host "Smoke complete."
