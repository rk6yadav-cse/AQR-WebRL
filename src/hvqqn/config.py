from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from hvqqn.tasks import DEFAULT_MAX_STEPS, FINAL_TASKS


@dataclass(frozen=True)
class DQNConfig:
    gamma: float = 0.99
    replay_capacity: int = 50000
    batch_size: int = 64
    learning_starts: int = 1000
    learning_rate: float = 3e-4
    encoder_learning_rate: float | None = None
    quantum_learning_rate: float | None = None
    train_every: int = 1
    gradient_steps_per_train: int = 1
    target_update_interval: int = 500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_fraction: float = 0.6
    grad_clip_norm: float = 1.0
    n_step: int = 1
    success_replay_fraction: float = 0.0
    priority_alpha: float = 0.0
    reward_shaping_lambda: float = 0.0


@dataclass(frozen=True)
class ModelConfig:
    hidden_dim: int = 128
    matched_hidden_dim: int = 8
    gnn_layers: int = 2
    gnn_dim: int = 96
    vqqn_qubits: int = 4
    vqqn_layers: int = 2
    vqqn_shots: int | None = None
    vqqn_noise: float = 0.0
    vqqn_entanglement: bool = True
    vqqn_data_reuploading: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    tasks: list[str] = field(default_factory=lambda: list(FINAL_TASKS))
    methods: list[str] = field(
        default_factory=lambda: ["random", "mlp_dqn", "gnn_dqn", "vqqn_dqn"]
    )
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    train_interactions: int = 10000
    eval_episodes: int = 100
    eval_interval: int = 0
    checkpoint_eval_episodes: int = 20
    checkpoint_interval: int = 0
    eval_seed_base: int = 100000
    render_mode: str = "headless"
    output_dir: Path = Path("results")
    checkpoint_dir: Path = Path("checkpoints")
    max_steps: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_MAX_STEPS))
    dqn: DQNConfig = field(default_factory=DQNConfig)
    model: ModelConfig = field(default_factory=ModelConfig)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}
    return experiment_config_from_dict(raw)


def experiment_config_from_dict(raw: dict[str, Any]) -> ExperimentConfig:
    dqn_raw = raw.get("dqn", {}) or {}
    model_raw = raw.get("model", {}) or {}
    output_dir = Path(raw.get("output_dir", "results"))
    checkpoint_dir = Path(raw.get("checkpoint_dir", "checkpoints"))
    max_steps = dict(DEFAULT_MAX_STEPS)
    max_steps.update(raw.get("max_steps", {}) or {})
    return ExperimentConfig(
        tasks=list(raw.get("tasks", FINAL_TASKS)),
        methods=list(raw.get("methods", ["random", "mlp_dqn", "gnn_dqn", "vqqn_dqn"])),
        seeds=[int(seed) for seed in raw.get("seeds", [0, 1, 2])],
        train_interactions=int(raw.get("train_interactions", 10000)),
        eval_episodes=int(raw.get("eval_episodes", 100)),
        eval_interval=int(raw.get("eval_interval", 0)),
        checkpoint_eval_episodes=int(raw.get("checkpoint_eval_episodes", 20)),
        checkpoint_interval=int(raw.get("checkpoint_interval", 0)),
        eval_seed_base=int(raw.get("eval_seed_base", 100000)),
        render_mode=str(raw.get("render_mode", "headless")),
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
        max_steps={str(key): int(value) for key, value in max_steps.items()},
        dqn=DQNConfig(**dqn_raw),
        model=ModelConfig(**model_raw),
    )
