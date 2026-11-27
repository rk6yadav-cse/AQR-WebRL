<#
.SYNOPSIS
  Verify the AQR-WebRL installation: unit tests, then a tiny end-to-end run of every
  method and evaluation stage on two tasks, plus multi-task/held-out training.
  Takes roughly 20-30 minutes. Results are NOT meaningful numbers.
#>
param([string]$Device = "cuda")

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
Push-Location $RepoRoot
try {
    & $Python -m pytest tests -q
    if ($LASTEXITCODE -ne 0) { throw "Unit tests failed" }
    & $Python -m aqr_webrl.run --config configs\aqr\smoke.yaml --suite-id smoke --device $Device
    if ($LASTEXITCODE -ne 0) { throw "Smoke suite failed" }
    & $Python -m aqr_webrl.run --config configs\aqr\smoke_multitask.yaml --suite-id smoke_multitask --device $Device
    if ($LASTEXITCODE -ne 0) { throw "Multi-task smoke suite failed" }
    Write-Host "Smoke test passed. Tables: results\aqr\smoke\tables, figures: results\aqr\smoke\figures"
}
finally {
    Pop-Location
}
