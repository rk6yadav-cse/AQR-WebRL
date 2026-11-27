param(
    [string]$SuiteId = "paper_full_scale_cuda",
    [string]$PaperRoot = "",
    [string]$Device = "cuda",
    [switch]$SkipNoise,
    [switch]$ConfirmFullScale,
    [switch]$NoResume
)

$ErrorActionPreference = "Stop"
if (-not $ConfirmFullScale) {
    throw "Full-scale suite can take weeks/months with the current VQQN simulator. Re-run with -ConfirmFullScale only if you really want that."
}

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
if ([string]::IsNullOrWhiteSpace($PaperRoot)) {
    $PaperRoot = Join-Path "results\paper_runs" $SuiteId
}

$Runner = Join-Path $RepoRoot ".venv\Scripts\hvqqn-run-experiment.exe"
$Configs = @(
    "configs\paper_main.yaml",
    "configs\paper_ablation_vqqn_4q_l1.yaml",
    "configs\paper_ablation_vqqn_4q_l2.yaml",
    "configs\paper_ablation_vqqn_6q_l2.yaml",
    "configs\paper_ablation_vqqn_no_entanglement.yaml",
    "configs\paper_ablation_vqqn_no_reuploading.yaml"
)

$Args = @("--configs") + $Configs + @(
    "--suite-id", $SuiteId,
    "--paper-root", $PaperRoot,
    "--device", $Device
)

if (-not $SkipNoise) {
    $Args += @("--run-noise-eval", "--noise-only-configs", "paper_main")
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
