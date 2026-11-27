param(
    [int]$Episodes = 50,
    [string]$OutputDir = "results\rule_based_sanity"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")

Push-Location $RepoRoot
try {
    .\.venv\Scripts\python.exe -m hvqqn.training.rule_based `
        --tasks miniwob/click-button-v1 miniwob/enter-text-v1 `
        --episodes $Episodes `
        --output-dir $OutputDir
}
finally {
    Pop-Location
}
