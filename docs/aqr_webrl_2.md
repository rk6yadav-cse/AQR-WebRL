# AQR-WebRL 2.0: implementation and experiment protocol

This document maps `AQR-WebRL 2.0 upgrade plan.pdf` onto the code in `src/aqr_webrl`,
records the design decisions the plan leaves open, and lists the commands for every stage.
VQ-WebRL 1.0 (`src/hvqqn`, `configs/*.yaml`, `results/paper_runs`) is untouched and frozen
in `archive/vq_webrl_1.0/` (source zip + SHA-256 manifest of all v1.0 results).

## 1. Plan section -> implementation

| Plan item | Where |
|---|---|
| Keep DOM graph, GNN encoder, candidate actions, Double DQN, replay | `env/encoding.py`, `models/gnn_encoder.py`, `agents/dqn.py`, `agents/replay.py` (candidate generator reused from `hvqqn`) |
| Adaptive quantum gate g(s,a) = sigma(f_G(h_sa)) | `models/adaptive_gate.py` |
| Residual fusion Q_AQR = Q_C + g * Q_Q | `models/networks.py::AdaptiveResidualQNetwork` |
| Soft gate in training, calibrated hard gate at inference, real circuit skipping | `networks.py` (phase `eval` skips closed rows), `training/train.py::gate_calibration_samples` |
| Cost-aware objective L_TD + lambda_C L_compute + lambda_G L_gate | `agents/dqn.py` (`compute_cost_weight`, `budget`/`budget_weight`, `binarize_weight`) |
| Exact quantum-call accounting | branch call counters per phase (`train`/`act`/`target`/`eval`), `cost.csv`, `evaluation.csv` |
| Candidate shortlisting + recall loss | `aqr_shortlist_dqn`, `gate.shortlist_k`, `shortlist_recall` evaluation |
| B1 tuned GNN-DQN | `gnn_dqn` + `configs/aqr/baselines/stage2_tuning.yaml` |
| B2 parameter-matched GNN-DQN | `gnn_matched_dqn`, auto-sized to the VQQN branch (19,957 vs 20,021 params) |
| B3 GNN + Fourier critic | `fourier_dqn`: same projection/readout as VQQN, 8 learnable Fourier features = 40 core params = the circuit's 40 |
| B4 pure VQQN / B5 residual VQQN | `vqqn_dqn`, `residual_vqqn_dqn` |
| P1 / C1 / C2 | `aqr_dqn`, `aqr_classical_dqn` (gate + Fourier branch), `aqr_random_gate_dqn` |
| Whole-agent parameter counts, reported separately | `models/factory.py::parameter_breakdown` -> `tables/model_cost.csv` |
| Three budgets (interactions / capacity / measured compute) | final tables (equal interactions), B2 (capacity), `tables/equal_compute.csv` (success at a common wall-clock budget) |
| Grounding quality independent of the Q-network | `python -m aqr_webrl.audit` |
| Level 1: 8 main + 4 held-out task families | `tasks.py`, `training_mode: multi_task`, `configs/aqr/evaluation/generalization_multitask.yaml` |
| Level 2: unseen DOM/interface variants | `env/perturbations.py` (shuffle, geometry, paraphrase, injected distractors, combined) |
| Circuit ablations (qubits, layers, encoding, entanglement) | `quantum/circuits.py::CircuitSpec`, `configs/aqr/ablations/circuit_*.yaml` |
| Finite-shot and noisy evaluation | `quantum/noise.py` (density matrix, Qiskit-convention depolarizing + readout, shot sampling) |
| Gradient / usage diagnostics | `training.csv` (core gradient norms, saturation, gate mean, open fraction) -> `quantum_diagnostics.csv` |
| Pre-registered primary contrast, paired seeds, multiplicity correction | `primary_contrast` / `secondary_contrasts` in configs -> `primary_contrast.csv`, `secondary_contrasts.csv` (Holm) |
| Hierarchical supplementary analysis | `hier_ci95_*` columns in `success_by_task.csv` |
| Reproducibility record | `environment.json` (versions, Chrome, git commit or source-tree SHA-256), `suite.json`, per-run `run.json` |

### Not implemented: Level 3 (WebArena / WorkArena)

The plan requires a validated adapter and separate reporting of unsupported actions before
any such experiment. The current agent can only click elements and type the task's given
field values, and it is trained from scratch per task. WebArena needs free-form typing,
long multi-page horizons and self-hosted Docker sites, and its large DOMs multiply the
candidate (and circuit) count. Every method would likely score near zero, which cannot
separate quantum from classical critics. Harder MiniWoB families (`click-checkboxes-large`,
`book-flight-nodelay`, ...) are a better external-validity extension for this agent.

## 2. Corrections relative to VQ-WebRL 1.0

| v1.0 issue | AQR-WebRL 2.0 |
|---|---|
| One PennyLane QNode call per candidate row (~6 ms each; VQQN runs ~5 h) | Batched PyTorch statevector simulator, ~140x faster; equal to PennyLane `default.qubit` to 1e-10 (tests) |
| `selected_or_tampered = max(flags)` fired on every leaf; `targeted` used as input | Only `focused`/`tampered` used; `targeted` never an input |
| Prioritized replay without importance-sampling weights | IS weights for the exact mixture (success oversampling + priorities), beta 0.4 -> 1.0 |
| Shaping potential non-zero at terminal states | Phi(terminal) = 0 |
| Recovery checkpoints pickled raw observations incl. screenshots (2.4 GB each) | Replay stores encoded tensors; recovery file removed when a run completes |
| VQQN suite ran baselines at a reduced update budget (batch 32, 2 steps) | Every method: batch 64, 4 gradient steps per 4 interactions |
| "Matched" critic had 4,897 params vs VQQN's 19,957 | B2 auto-matched to the VQQN branch (within 0.3%) |
| Quantum readout trained at the higher quantum learning rate | Readouts in the base group; circuit params and Fourier params share `branch_learning_rate` |
| Training/eval seeds overlapped across training seeds; eval instances differed per seed | Disjoint train / validation / test / tuning / audit seed ranges; identical test instances for every method and seed |
| Exact permutation p-value with a spurious +1 (min p = 0.09 at n = 5) | Exact enumeration without +1; `min_attainable_p` reported with every contrast |

## 3. Design decisions the plan leaves open

- **Gate training.** Soft gate everywhere in training (the plan's recommendation). At
  inference the gate is a hard decision `g > tau` that skips the circuit. tau is calibrated
  per quantum-use budget from the *final* model's gate values on recent training states,
  never from test episodes. The gate is forced open for `warmup_updates` so the quantum
  branch learns before routing starts, which avoids the mixture-of-experts starvation
  failure. A small binarisation penalty keeps soft and hard behaviour consistent.
- **Gate inputs.** State-action features (detached, so the cost loss cannot distort the
  shared encoder) plus the classical Q-value and its margin to the best candidate, so the
  gate can target close calls.
- **Cost units.** Simulator wall-clock is reported, but it is not a hardware claim. The
  hardware-relevant unit is circuit executions x shots (`projected_qpu_shots_training`,
  `quantum_usage_rate`). With the batched simulator, the quantum branch is cheap in
  simulation, so resource claims must use these projected QPU units.
- **Training savings.** A soft gate saves nothing during training; the shortlist variant
  and the C2 random gate do. Report inference-time and training-time calls separately.
- **Primary contrast.** Pre-registered in the config and two-sided by default. Switch to
  `alternative: greater` only if the directional H1 is registered before the study.

## 4. Seeds and instances

| Range | Use |
|---|---|
| 1,000,000 + 100,000 * seed + episode | training episodes |
| 20,000,000 + task offset + k | validation instances (learning curves, AUC, gate checks) |
| 30,000,000 + task offset + k | final test instances (same for every method and seed) |
| 40,000,000 + ... | tuning-suite test instances |
| 50,000,000 + ... | grounding audit |
| training seeds 100-101 | hyperparameter tuning only; final studies use seeds 0-9 |

## 5. Measured cost and study budget

Measured 2026-09-24 on the development laptop at `base.yaml` settings, with two shards
running concurrently (`results/aqr/benchmark_timing`). Re-measure on another machine with
`.\scripts\aqr\run_suite.ps1 -Config configs\aqr\benchmark_timing.yaml -Shards 2`.

| Method | s / interaction | 10k-interaction run | v1.0 equivalent |
|---|---:|---:|---:|
| gnn_dqn | 0.081 | ~14 min | ~31 min (at half the update budget) |
| fourier_dqn | 0.082 | ~14 min | - |
| vqqn_dqn | 0.119 | ~20 min | ~5.3 h |
| aqr_dqn | 0.124 | ~21 min | - |

| Stage | Config | Runs | Sequential | 4 shards |
|---|---|---:|---:|---:|
| 2a tuning | `baselines/stage2_tuning.yaml` | 288 | ~42 h | ~11 h |
| 2b decisive | `baselines/stage2_decisive.yaml` | 210 | ~53 h | ~13 h |
| 4 main | `proposed/stage4_main.yaml` | 720 | ~204 h | ~51 h |
| 5 gate study | `ablations/gate_study.yaml` | 100 | ~36 h | ~9 h |
| 5 gate budgets | `ablations/gate_training_budgets.yaml` | 30 | ~12 h | ~3 h |
| 5 circuits | `ablations/circuit_capacity.yaml` + `circuit_structure.yaml` | 90 | ~32 h | ~8 h |
| 5 reward | `ablations/reward_sparse.yaml` | 60 | ~19 h | ~5 h |
| 5 generalisation | `evaluation/generalization_multitask.yaml` | 30 | ~38 h | ~9 h |

About 17-18 days sequential, or roughly 5 days of wall-clock with 4 shards, plus a few
hours for the noise and perturbation re-evaluations. Shard speed-up is not perfectly
linear (CPU contention), and tasks with more candidates (form-sequence-2: 16) cost
more per interaction, so treat these as estimates.

## 6. Task selection

The plan's `form-sequence`, `click-scroll-list` (main) and `choose-list`, `click-dialog`
(held-out) fail the pre-study grounding audit under the declared action space. They were
replaced by same-family tasks before any model was trained; the evidence is in
`docs/aqr_task_selection.md`.

## 7. Commands (PowerShell, from `C:\Codes\HVQQN`)

See `README.md` ("AQR-WebRL 2.0") for the ordered command list.
