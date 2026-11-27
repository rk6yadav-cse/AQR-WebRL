param(
    [string]$SuiteId = "paper_grounding_validation_cuda",
    [string]$PaperRoot = "",
    [string]$Device = "cuda",
    [switch]$NoResume
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
if ([string]::IsNullOrWhiteSpace($PaperRoot)) {
    $PaperRoot = Join-Path "results\paper_runs" $SuiteId
}

$Runner = Join-Path $RepoRoot ".venv\Scripts\hvqqn-run-experiment.exe"
$Args = @(
    "--configs", "configs\paper_grounding_validation.yaml",
    "--suite-id", $SuiteId,
    "--paper-root", $PaperRoot,
    "--device", $Device,
    "--isolate-artifacts"
)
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
