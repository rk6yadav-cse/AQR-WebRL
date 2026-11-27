param(
    [string]$SuiteId = "paper_vqqn_validation_seed01_cuda",
    [string]$PaperRoot = "",
    [string]$Device = "cuda",
    [switch]$SkipNoise,
    [switch]$NoResume
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
if ([string]::IsNullOrWhiteSpace($PaperRoot)) {
    $PaperRoot = Join-Path "results\paper_runs" $SuiteId
}

$Runner = Join-Path $RepoRoot ".venv\Scripts\hvqqn-run-experiment.exe"
$Args = @(
    "--configs", "configs\paper_vqqn_validation_seed01.yaml",
    "--suite-id", $SuiteId,
    "--paper-root", $PaperRoot,
    "--device", $Device,
    "--isolate-artifacts"
)

if (-not $SkipNoise) {
    $Args += @("--run-noise-eval", "--noise-only-configs", "paper_vqqn_validation_seed01")
}
if (-not $NoResume) {
    $Args += @("--resume")
}

Push-Location $RepoRoot
try {
    & $Runner @Args
}
finally {
    Pop-Location
}
