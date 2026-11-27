<#
.SYNOPSIS
  Plan Stage 1: freeze VQ-WebRL 1.0 and re-run its seed 0 with the ORIGINAL v1.0 code
  (src/hvqqn, untouched) and configuration, then compare with the frozen results.

  The v1.0 VQQN simulator is slow (~5 h per click-button run), so the full seed-0 re-run
  takes roughly 18 h. Use -ClassicalOnly for a ~2.5 h partial check of the pipeline.
#>
param(
    [string]$Device = "cuda",
    [switch]$ClassicalOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
Push-Location $RepoRoot
try {
    if (-not (Test-Path "archive\vq_webrl_1.0\vq_webrl_1.0_source.zip")) {
        & $Python scripts\aqr\freeze_v1.py
    }
    $Config = "configs\paper_repro_v1_seed0.yaml"
    if ($ClassicalOnly) {
        $Config = "results\aqr\v1_repro_classical_seed0.yaml"
        New-Item -ItemType Directory -Force "results\aqr" | Out-Null
        (Get-Content "configs\paper_repro_v1_seed0.yaml") |
            Where-Object { $_ -notmatch "^\s+- (vqqn_dqn|residual_vqqn_dqn)$" } |
            Set-Content -Encoding utf8 $Config
    }
    $SuiteId = "v1_repro_seed0"
    # A Ctrl+C during v1.0's in-place recovery save leaves a truncated *_latest.pt that
    # makes --resume crash; move such files aside so the affected run restarts cleanly.
    & $Python scripts\aqr\check_recovery_checkpoints.py --root "checkpoints\paper_artifacts\$SuiteId"
    if ($LASTEXITCODE -ne 0) { throw "Recovery checkpoint check failed" }
    Write-Host "To stop: press Ctrl+C ONCE and wait. v1.0 then saves a large recovery file;"
    Write-Host "a second Ctrl+C corrupts it (it would be quarantined on the next start)."
    & (Join-Path $RepoRoot ".venv\Scripts\hvqqn-run-experiment.exe") `
        --configs $Config --suite-id $SuiteId --paper-root "results\paper_runs\$SuiteId" `
        --device $Device --isolate-artifacts --resume
    if ($LASTEXITCODE -ne 0) { throw "v1.0 reproduction run failed" }
    & $Python scripts\aqr\compare_v1_reproduction.py --repro-root "results\paper_runs\$SuiteId"
}
finally {
    Pop-Location
}
