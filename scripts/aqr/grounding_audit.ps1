<#
.SYNOPSIS
  Candidate-grounding audit (independent of any Q-network) for the main and held-out
  task suites, clean and under every Level-2 perturbation. Run before freezing tasks.
#>
param([int]$Episodes = 50)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Push-Location $RepoRoot
try {
    & (Join-Path $RepoRoot ".venv\Scripts\python.exe") -m aqr_webrl.audit --episodes $Episodes `
        --perturbations none shuffle_order geometry_shift paraphrase distractors combined `
        --output results\aqr\grounding_audit\audit.csv
}
finally {
    Pop-Location
}
