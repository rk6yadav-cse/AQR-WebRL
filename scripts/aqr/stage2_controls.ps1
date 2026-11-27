<#
.SYNOPSIS
  Plan Stage 2: resolve the classical-baseline confound.

  2a  equal-opportunity hyperparameter search on development seeds (stage2_tuning)
  2b  select each method's hyperparameters from validation AUC
  2c  the decisive experiment: tuned GNN, matched GNN, Fourier-40, VQQN, residual VQQN,
      residual Fourier on 3 tasks x 10 fresh seeds (stage2_decisive)

  Read results\aqr\stage2_decisive\tables\primary_contrast.csv before Stage 3/4: it
  decides whether the paper follows outcome A/B (quantum branch adds value) or C.
#>
param(
    [int]$Shards = 4,
    [string]$Device = "cuda",
    [switch]$SkipTuning
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$RunSuite = Join-Path $PSScriptRoot "run_suite.ps1"
Push-Location $RepoRoot
try {
    if (-not $SkipTuning) {
        & $RunSuite -Config configs\aqr\baselines\stage2_tuning.yaml -Shards $Shards -Device $Device
        if ($LASTEXITCODE -ne 0) { throw "Tuning suite reported failures; re-run to resume." }
        & $Python -m aqr_webrl.select_hparams --suite-root results\aqr\stage2_tuning `
            --metric auc --output configs\aqr\selected\stage2_hparams.yaml
        if ($LASTEXITCODE -ne 0) { throw "Hyperparameter selection failed" }
    }
    & $RunSuite -Config configs\aqr\baselines\stage2_decisive.yaml -Shards $Shards -Device $Device
    Write-Host "Decisive result: results\aqr\stage2_decisive\tables\primary_contrast.csv"
}
finally {
    Pop-Location
}
