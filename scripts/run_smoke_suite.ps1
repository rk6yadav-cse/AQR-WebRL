param(
    [string]$SuiteId = "smoke_multi",
    [string]$PaperRoot = "",
    [string]$Device = "cuda"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
if ([string]::IsNullOrWhiteSpace($PaperRoot)) {
    $PaperRoot = Join-Path "results\paper_runs" $SuiteId
}

$Runner = Join-Path $RepoRoot ".venv\Scripts\hvqqn-run-experiment.exe"
$Args = @(
    "--configs", "configs\smoke.yaml", "configs\smoke_vqqn.yaml",
    "--suite-id", $SuiteId,
    "--paper-root", $PaperRoot,
    "--device", $Device
)

Push-Location $RepoRoot
try {
    & $Runner @Args
}
finally {
    Pop-Location
}
