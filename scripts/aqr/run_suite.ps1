<#
.SYNOPSIS
  Run one AQR-WebRL suite, optionally as N parallel shards, then build its tables.

.EXAMPLE
  .\scripts\aqr\run_suite.ps1 -Config configs\aqr\baselines\stage2_decisive.yaml -Shards 4

  Re-running the same command resumes: completed runs are skipped and interrupted runs
  continue from their recovery checkpoint.
#>
param(
    [Parameter(Mandatory = $true)][string]$Config,
    [string]$SuiteId = "",
    [int]$Shards = 1,
    [string]$Device = "cuda",
    [string]$SimulatorDevice = "cpu",
    [string[]]$Methods = @(),
    [string[]]$Seeds = @(),
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if ([string]::IsNullOrWhiteSpace($SuiteId)) {
    $SuiteId = [System.IO.Path]::GetFileNameWithoutExtension($Config)
}

$Common = @("-m", "aqr_webrl.run", "--config", $Config, "--suite-id", $SuiteId, "--device", $Device,
            "--simulator-device", $SimulatorDevice)
if ($Methods.Count -gt 0) { $Common += @("--methods") + $Methods }
if ($Seeds.Count -gt 0) { $Common += @("--seeds") + $Seeds }

Push-Location $RepoRoot
try {
    if ($DryRun) {
        $Calibration = "results\aqr\benchmark_timing"
        $Extra = @("--dry-run", "--num-shards", "$Shards")
        if (Test-Path $Calibration) { $Extra += @("--calibrate-from", $Calibration) }
        & $Python @Common @Extra
        exit $LASTEXITCODE
    }

    if ($Shards -le 1) {
        & $Python @Common
        exit $LASTEXITCODE
    }

    # Parallel shards: each owns every Nth run and writes only its own run folders.
    $Threads = [Math]::Max(1, [Math]::Floor([Environment]::ProcessorCount / (2 * $Shards)))
    $LogDir = Join-Path "results\aqr\$SuiteId" "logs"
    New-Item -ItemType Directory -Force $LogDir | Out-Null
    $Processes = @()
    for ($Shard = 0; $Shard -lt $Shards; $Shard++) {
        $ShardArgs = $Common + @("--shard", "$Shard", "--num-shards", "$Shards", "--torch-threads", "$Threads")
        $Log = Join-Path $LogDir "shard_$Shard.log"
        $ErrLog = Join-Path $LogDir "shard_$Shard.err.log"
        Write-Host "Starting shard $Shard/$Shards -> $Log"
        $Processes += Start-Process -FilePath $Python -ArgumentList $ShardArgs -NoNewWindow -PassThru `
            -RedirectStandardOutput $Log -RedirectStandardError $ErrLog
        Start-Sleep -Seconds 5   # stagger Chrome start-up
    }
    Write-Host "Waiting for $Shards shards. Follow progress with:"
    Write-Host "  Get-Content $LogDir\shard_0.log -Wait"
    foreach ($Process in $Processes) {
        $Process.WaitForExit()
        $Process.Refresh()
    }
    $Failed = @($Processes | Where-Object { $null -ne $_.ExitCode -and $_.ExitCode -ne 0 })
    & $Python -m aqr_webrl.run --config $Config --suite-id $SuiteId --finalize-only
    $RunStatus = Join-Path "results\aqr\$SuiteId\tables" "run_status.csv"
    $Incomplete = @()
    if (Test-Path $RunStatus) {
        $Incomplete = @(Import-Csv $RunStatus | Where-Object { $_.status -ne "complete" })
    }
    if ($Failed.Count -gt 0 -or $Incomplete.Count -gt 0) {
        Write-Warning "$($Failed.Count) shard process(es) failed and $($Incomplete.Count) run(s) are incomplete; see $LogDir. Re-run to retry them."
        exit 1
    }
}
finally {
    Pop-Location
}
