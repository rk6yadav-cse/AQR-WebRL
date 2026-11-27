<#
.SYNOPSIS
  Plan Stage 5: mechanism, robustness and generalisation studies.

  -Study gate          RQ3 learned vs random gate, shortlist, budgets (ablations\gate_study)
  -Study gate_budgets  AQR trained with different quantum-use budgets
  -Study circuit       RQ6 qubits x layers and entanglement x encoding screens
  -Study reward        sparse vs shaped reward ablation
  -Study noise         RQ5 finite-shot/noisy evaluation of Stage-4 checkpoints (no retraining)
  -Study perturbation  RQ4 Level-2 interface variants of Stage-4 checkpoints (no retraining)
  -Study generalization RQ4 multi-task training + 4 held-out task families
  -Study all           everything above, in that order
#>
param(
    [ValidateSet("gate", "gate_budgets", "circuit", "reward", "noise", "perturbation", "generalization", "all")]
    [string]$Study = "all",
    [int]$Shards = 4,
    [string]$Device = "cuda",
    [string]$MainSuite = "stage4_main",
    [string[]]$NoiseSeeds = @("0", "1", "2")
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$RunSuite = Join-Path $PSScriptRoot "run_suite.ps1"

function Run-Study([string]$Name) {
    switch ($Name) {
        "gate" { & $RunSuite -Config configs\aqr\ablations\gate_study.yaml -Shards $Shards -Device $Device }
        "gate_budgets" { & $RunSuite -Config configs\aqr\ablations\gate_training_budgets.yaml -Shards $Shards -Device $Device }
        "circuit" {
            & $RunSuite -Config configs\aqr\ablations\circuit_capacity.yaml -Shards $Shards -Device $Device
            & $RunSuite -Config configs\aqr\ablations\circuit_structure.yaml -Shards $Shards -Device $Device
        }
        "reward" { & $RunSuite -Config configs\aqr\ablations\reward_sparse.yaml -Shards $Shards -Device $Device }
        "noise" {
            & $Python -m aqr_webrl.evaluate_suite --suite-root "results\aqr\$MainSuite" `
                --eval-config configs\aqr\quantum_noise\noise_eval.yaml --stages noise `
                --methods vqqn_dqn residual_vqqn_dqn aqr_dqn aqr_random_gate_dqn --seeds @NoiseSeeds --device $Device
        }
        "perturbation" {
            & $Python -m aqr_webrl.evaluate_suite --suite-root "results\aqr\$MainSuite" `
                --eval-config configs\aqr\evaluation\perturbation_eval.yaml --stages perturbation --device $Device
        }
        "generalization" { & $RunSuite -Config configs\aqr\evaluation\generalization_multitask.yaml -Shards $Shards -Device $Device }
    }
}

Push-Location $RepoRoot
try {
    if ($Study -eq "all") {
        foreach ($Name in @("gate", "gate_budgets", "circuit", "reward", "noise", "perturbation", "generalization")) {
            Run-Study $Name
        }
    }
    else {
        Run-Study $Study
    }
}
finally {
    Pop-Location
}
