# HVQQN

> **AQR-WebRL 2.0** (adaptive quantum-classical residual RL) now lives in `src/aqr_webrl`
> next to the frozen VQ-WebRL 1.0 code. See [AQR-WebRL 2.0](#aqr-webrl-20) below and
> `docs/aqr_webrl_2.md`. Everything from here to that section describes VQ-WebRL 1.0.

MiniWoB++ experiment code for VQ-WebRL:

- Random valid-action baseline
- MLP-DQN baseline
- Pure-PyTorch GNN-DQN baseline
- Parameter-matched GNN-DQN baseline
- GNN + VQQN-DQN with a PennyLane variational quantum critic
- Residual hybrid VQQN-DQN critic

Run commands from the repository root. The v4 release includes the `MiniWoB-plusplus`
environment snapshot used by the experiments, and `requirements.txt` installs it in
editable mode.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Verified Setup

```powershell
.\.venv\Scripts\python.exe smoke_test.py
.\.venv\Scripts\python.exe -m pytest -q
```

## Smoke Experiment

```powershell
.\.venv\Scripts\hvqqn-run-experiment.exe --config configs\smoke.yaml --skip-eval --device cuda
```

Multi-config smoke test for the paper-result writer:

```powershell
.\scripts\run_smoke_suite.ps1 -SuiteId smoke_multi -Device cuda
```

## Single Training Run

```powershell
.\.venv\Scripts\hvqqn-train.exe `
  --method mlp_dqn `
  --task miniwob/click-button-v1 `
  --seed 0 `
  --train-interactions 10000 `
  --device cuda
```

Methods:

- `mlp_dqn`
- `gnn_dqn`
- `gnn_matched_dqn`
- `vqqn_dqn`
- `residual_vqqn_dqn`

## Grounding Sanity Check

Run this before expensive RL experiments. It verifies that the current candidate
generator and instruction-action grounding can solve the two easiest tasks:

```powershell
.\scripts\run_rule_sanity.ps1 -Episodes 50
```

The target is at least 90% success on `click-button-v1` and `enter-text-v1`.

## Classical Grounding Validation

Use this before VQQN ablations. It trains only Random, MLP-DQN, GNN-DQN, and
GNN-matched-DQN on the two development tasks with the upgraded grounded
representation, n-step replay, success replay, prioritized replay, and shaped
training reward:

```powershell
.\scripts\run_grounding_validation.ps1 -SuiteId paper_grounding_validation_cuda -Device cuda
```

Proceed to VQQN only after GNN-DQN consistently beats Random on these tasks.

## VQQN Validation

After classical grounding works, compare GNN-DQN, GNN-matched-DQN, pure VQQN-DQN,
and residual VQQN-DQN:

```powershell
.\scripts\run_vqqn_validation.ps1 -SuiteId paper_vqqn_validation_cuda -Device cuda
```

Use `-SkipNoise` for a faster validation run.

## Evaluation

```powershell
.\.venv\Scripts\hvqqn-eval.exe `
  --checkpoint checkpoints\mlp_dqn\click_button_v1_seed0.pt `
  --episodes 100 `
  --device cpu
```

## Quick Paper Pipeline Check

Use this when you want to verify the whole CSV/table pipeline quickly:

```powershell
.\scripts\run_quick_suite.ps1 -SuiteId paper_quick_cuda -Device cuda
```

## Feasible Paper Suite

```powershell
.\scripts\run_paper_suite.ps1 -SuiteId paper_feasible_cuda -Device cuda
```

The wrapper runs `paper_feasible_main` plus smaller VQQN ablation configs in one execution.
Noise evaluation is run only for `paper_feasible_main` by default; add `-SkipNoise` to skip
the ideal/low/moderate/high frozen-VQQN noise pass.

This suite is a methodology/debugging run, not final publishable evidence. It now
uses true Double DQN, fair held-out evaluation seeds, periodic held-out evaluation
checkpoints for learning AUC, and a `gnn_matched_dqn` parameter-matched baseline.
It also uses candidate-node GNN embeddings, explicit instruction/action matching
features, stricter candidate filtering, n-step replay, success replay, prioritized
replay, and optional potential-based reward shaping.
Final paper runs still require a larger training budget and stronger classical
learning before claiming a VQQN improvement.

The original 10-seed, 8-task full-scale suite is intentionally guarded because
the PennyLane VQQN simulator is CPU-bound and can take weeks or longer:

```powershell
.\scripts\run_full_scale_suite.ps1 -SuiteId paper_full_scale_cuda -Device cuda -ConfirmFullScale
```

With `torch==2.12.1+cu126`, MLP-DQN and GNN-DQN run on the RTX GPU when `--device cuda` is used. VQQN-DQN keeps the PennyLane quantum circuit on CPU internally and runs the classical encoder on CUDA, which is usually the right split for a 4-6 qubit simulator.

For VQQN runs, the practical configs use small batches and `train_every > 1` to
avoid running a quantum optimizer update on every browser interaction.

The run writes a paper bundle under `results\paper_runs\<suite-id>`:

- `raw\episode_metrics.csv`
- `raw\training_metrics.csv`
- `raw\quantum_metrics.csv`
- `raw\evaluation_metrics.csv`
- `raw\model_cost_metrics.csv`
- `tables\success_rate_table.csv`
- `tables\success_at_budget.csv`
- `tables\steps_to_success.csv`
- `tables\training_auc.csv`
- `tables\interactions_to_success.csv`
- `tables\benchmark_complexity.csv`
- `tables\training_dynamics.csv`
- `tables\model_cost.csv`
- `tables\quantum_diagnostics.csv`
- `tables\noise_robustness.csv`
- `tables\statistical_comparison.csv`
- `manifest.json`
- `environment_info.json`

For multi-config runs, JSON logs and checkpoints are isolated under `results\paper_artifacts\<suite-id>\<config-name>` and `checkpoints\paper_artifacts\<suite-id>\<config-name>`, so ablation checkpoints cannot overwrite one another.

## AQR-WebRL 2.0

Implementation of `AQR-WebRL 2.0 upgrade plan.pdf` in `src/aqr_webrl` (design, plan
mapping and v1.0 corrections: `docs/aqr_webrl_2.md`). VQ-WebRL 1.0 stays untouched and is
frozen in `archive/vq_webrl_1.0/`.

Methods: `random`, `mlp_dqn`, B1 `gnn_dqn`, B2 `gnn_matched_dqn`, B3 `fourier_dqn`,
B4 `vqqn_dqn`, B5 `residual_vqqn_dqn`, `residual_fourier_dqn`, P1 `aqr_dqn`,
C1 `aqr_classical_dqn`, C2 `aqr_random_gate_dqn`, `aqr_shortlist_dqn`.

Measured cost: a 10k-interaction run takes ~14 min (classical) and ~20 min (VQQN/AQR),
against ~5.3 h per VQQN run in v1.0. The full study (Stages 2-5) is about 5 days of
wall-clock time with 4 shards; per-stage estimates are in `docs/aqr_webrl_2.md`.
Task list: `docs/aqr_task_selection.md` (4 of the plan's tasks failed the grounding
audit and were replaced before any training).

### Verify the installation (about 25 minutes)

```powershell
.\scripts\aqr\run_smoke.ps1
```

### Full study, in order

All commands run from `C:\Codes\HVQQN`. Every suite command can be interrupted and
re-run to resume. `-Shards N` runs N processes in parallel; start with 3-4 on the
RTX 4070 laptop. Use `-DryRun` on `run_suite.ps1` to list the runs and estimate time.

```powershell
# Stage 1 - freeze v1.0 (done) and re-run its seed 0 with the original code
.\scripts\aqr\stage1_reproduce_v1.ps1 -ClassicalOnly      # ~2.5 h; drop -ClassicalOnly for the full ~18 h check

# Grounding audit of all 12 tasks, clean and perturbed (before freezing the task list)
.\scripts\aqr\grounding_audit.ps1 -Episodes 50

# Stage 2 - tuning (equal grid for every method), selection, decisive experiment
.\scripts\aqr\stage2_controls.ps1 -Shards 4

# Stage 3 - AQR implementation checks (unit tests incl. PennyLane equivalence)
.\.venv\Scripts\python.exe -m pytest tests -q

# Stage 4 - primary evaluation, 8 tasks x 9 methods x 10 seeds
.\scripts\aqr\stage4_main.ps1 -Shards 4

# Stage 5 - mechanism, robustness and generalisation
.\scripts\aqr\stage5_mechanism.ps1 -Study all -Shards 4

# Tables and figures for any suite (also rebuilt automatically after each suite)
.\.venv\Scripts\python.exe -m aqr_webrl.tables --suite-root results\aqr\stage4_main
```

Results: `results\aqr\<suite>\tables\*.csv` and `figures\*.png`; per-run raw files in
`results\aqr\<suite>\runs\<run_id>\`; checkpoints in `checkpoints\aqr\<suite>\`.
