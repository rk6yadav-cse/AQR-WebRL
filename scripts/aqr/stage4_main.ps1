<#
.SYNOPSIS
  Plan Stage 4: primary evaluation on the frozen 8-task suite (10 seeds, all B/P/C
  methods, gate-budget evaluation). Run the grounding audit first and freeze the task
  list; register primary_contrast in configs\aqr\proposed\stage4_main.yaml before starting.
#>
param(
    [int]$Shards = 4,
    [string]$Device = "cuda"
)

$ErrorActionPreference = "Stop"
$RunSuite = Join-Path $PSScriptRoot "run_suite.ps1"
& $RunSuite -Config configs\aqr\proposed\stage4_main.yaml -Shards $Shards -Device $Device
Write-Host "Primary result: results\aqr\stage4_main\tables\primary_contrast.csv"
