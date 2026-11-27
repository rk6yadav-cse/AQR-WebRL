"""Experiment configuration for AQR-WebRL 2.0.

Configs are YAML files that may ``extends:`` a parent file (deep-merged). Every run
resolves its final settings as::

    suite defaults <- tuned hyperparameters (hparams_file) <- method_overrides <- variant

so each method gets its own (tuned) hyperparameters while the suite-level settings
(tasks, seeds, budgets, evaluation protocol) stay identical for every method.
"""
from __future__ import annotations

import copy
import itertools
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import yaml

from aqr_webrl.tasks import DECISIVE_TASKS, TEST_SEED_BASE, VALIDATION_SEED_BASE


@dataclass(frozen=True)
class DQNConfig:
    gamma: float = 0.99
    replay_capacity: int = 50000
    batch_size: int = 64
    learning_starts: int = 500
    learning_rate: float = 3e-4
    encoder_learning_rate: float | None = 1e-4
    # Learning rate for the 40-ish "core" parameters of a branch: circuit rotations and
    # input scales for VQQN, frequencies and phases for the Fourier control.
    branch_learning_rate: float | None = 1e-3
    gate_learning_rate: float | None = None
    train_every: int = 4
    gradient_steps_per_train: int = 4
    target_update_interval: int = 500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_fraction: float = 0.6
    grad_clip_norm: float = 1.0
    n_step: int = 3
    success_replay_fraction: float = 0.35
    success_priority_boost: float = 2.0
    priority_alpha: float = 0.6
    priority_beta_start: float = 0.4
    priority_beta_end: float = 1.0
    reward_shaping_lambda: float = 0.1


@dataclass(frozen=True)
class ModelConfig:
    hidden_dim: int = 128
    head_norm: str = "none"  # none | layernorm (a tuning knob for the classical head)
    gnn_layers: int = 2
    gnn_dim: int = 96
    projection_dim: int = 64
    # B2 capacity control: size the matched critic to this parameter count.
    # "vqqn_branch" = projection + circuit + readout of the configured VQQN.
    matched_target: str = "vqqn_branch"
    matched_hidden_dim: int | None = None
    # B3 Fourier control: None = choose the feature count that matches the circuit's
    # trainable parameter count (exact for 4 qubits x 2 layers: 8 x (4 + 1) = 40).
    fourier_features: int | None = None
    residual_scale_init: float = 0.1


@dataclass(frozen=True)
class QuantumConfig:
    qubits: int = 4
    layers: int = 2
    encoding: str = "reupload"  # angle | reupload
    entanglement: str = "ring"  # none | linear | ring
    observables: str = "z_zz"  # z | z_zz


@dataclass(frozen=True)
class GateConfig:
    mode: str = "learned"  # learned | random | always
    hidden_dim: int = 16
    init_bias: float = 2.0
    detach_features: bool = True
    use_classical_margin: bool = True
    compute_cost_weight: float = 0.01  # lambda_C * E[g]
    budget: float | None = None  # target quantum-use rate for L_gate
    budget_weight: float = 0.0  # lambda_G * (E[g] - budget)^2
    binarize_weight: float = 0.01  # pushes g towards {0, 1} so the hard gate matches
    warmup_updates: int = 500  # gate forced open while the branch starts learning
    random_rate: float = 0.5  # C2 random-gate probability
    threshold: float = 0.5  # default inference threshold when no budget is set
    calibration_states: int = 2000  # recent replay states used to calibrate the hard gate
    shortlist_k: int = 0  # >0: branch only scores the classical top-K candidates


@dataclass(frozen=True)
class NoiseCondition:
    name: str
    one_qubit_error: float = 0.0
    two_qubit_error: float = 0.0
    readout_error: float = 0.0
    shots: int | None = None


DEFAULT_NOISE_CONDITIONS = {
    "ideal": NoiseCondition("ideal"),
    "shots_100": NoiseCondition("shots_100", shots=100),
    "shots_1000": NoiseCondition("shots_1000", shots=1000),
    "low": NoiseCondition("low", 0.001, 0.005, 0.01, 1024),
    "moderate": NoiseCondition("moderate", 0.003, 0.010, 0.02, 1024),
    "high": NoiseCondition("high", 0.005, 0.020, 0.05, 1024),
}


@dataclass(frozen=True)
class Contrast:
    treatment: str
    control: str
    metric: str = "macro_success"
    alternative: str = "two-sided"  # two-sided | greater | less


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "aqr"
    training_mode: str = "single_task"  # single_task | multi_task
    tasks: list[str] = field(default_factory=lambda: list(DECISIVE_TASKS))
    heldout_tasks: list[str] = field(default_factory=list)
    methods: list[str] = field(default_factory=lambda: ["gnn_dqn"])
    seeds: list[int] = field(default_factory=lambda: [0])
    train_interactions: int = 10000
    render_mode: str = "headless"
    max_steps: dict[str, int] = field(default_factory=dict)
    # Evaluation protocol
    eval_episodes: int = 100
    eval_interval: int = 500
    checkpoint_eval_episodes: int = 20
    validation_seed_base: int = VALIDATION_SEED_BASE
    test_seed_base: int = TEST_SEED_BASE
    random_eval_episodes: int | None = None
    perturbation_eval: list[str] = field(default_factory=list)
    perturbation_eval_episodes: int = 50
    noise_eval: list[str] = field(default_factory=list)
    noise_eval_episodes: int = 50
    gate_budget_eval: list[float] = field(default_factory=list)
    gate_eval_episodes: int = 50
    shortlist_recall_eval: bool = False
    # Accounting and bookkeeping
    shots_per_circuit_call: int = 1000  # projected QPU cost of one analytic call
    recovery_interval: int = 1000
    keep_recovery_checkpoint: bool = False
    log_interval: int = 10
    # Analysis protocol (pre-registered before running the study)
    primary_contrast: Contrast | None = None
    secondary_contrasts: list[Contrast] = field(default_factory=list)
    # Model/learning defaults and per-method customisation
    dqn: DQNConfig = field(default_factory=DQNConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    quantum: QuantumConfig = field(default_factory=QuantumConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    noise_conditions: dict[str, NoiseCondition] = field(
        default_factory=lambda: dict(DEFAULT_NOISE_CONDITIONS)
    )
    method_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    hparams_file: str | None = None
    tuning_grid: dict[str, list[Any]] = field(default_factory=dict)
    source_path: str | None = None


@dataclass(frozen=True)
class ResolvedMethod:
    """Fully resolved settings for one method (or tuning variant)."""

    name: str
    base_method: str
    dqn: DQNConfig
    model: ModelConfig
    quantum: QuantumConfig
    gate: GateConfig
    overrides: dict[str, Any]


SECTION_TYPES = {
    "dqn": DQNConfig,
    "model": ModelConfig,
    "quantum": QuantumConfig,
    "gate": GateConfig,
}


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    raw = _load_with_extends(path, seen=set())
    return config_from_dict(raw, source_path=path)


def config_from_dict(raw: dict[str, Any], *, source_path: Path | None = None) -> ExperimentConfig:
    raw = copy.deepcopy(raw)
    raw.pop("extends", None)
    known = {f.name for f in fields(ExperimentConfig)}
    unknown = set(raw) - known - {"noise_conditions", "tuning"}
    if unknown:
        raise ValueError(f"Unknown config keys in {source_path}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        if key in SECTION_TYPES:
            kwargs[key] = _build_section(SECTION_TYPES[key], value or {}, key)
        elif key == "noise_conditions":
            conditions = dict(DEFAULT_NOISE_CONDITIONS)
            for name, spec in (value or {}).items():
                conditions[name] = NoiseCondition(name=name, **(spec or {}))
            kwargs[key] = conditions
        elif key == "primary_contrast":
            kwargs[key] = Contrast(**value) if value else None
        elif key == "secondary_contrasts":
            kwargs[key] = [Contrast(**item) for item in (value or [])]
        elif key == "tuning":
            kwargs["tuning_grid"] = dict((value or {}).get("grid", {}))
        elif key in {"seeds"}:
            kwargs[key] = [int(item) for item in value]
        elif key == "max_steps":
            kwargs[key] = {str(k): int(v) for k, v in (value or {}).items()}
        else:
            kwargs[key] = value
    if source_path is not None:
        kwargs["source_path"] = str(source_path)
    config = ExperimentConfig(**kwargs)
    _validate(config)
    return config


def resolve_methods(config: ExperimentConfig, *, allow_missing_hparams: bool = False) -> list[ResolvedMethod]:
    """Expand config.methods (and the tuning grid, if any) into resolved methods."""
    tuned = _load_hparams(config.hparams_file, allow_missing=allow_missing_hparams)
    resolved: list[ResolvedMethod] = []
    grid_points = _grid_points(config.tuning_grid)
    for method in config.methods:
        base = method.split("@", 1)[0]
        layers: list[dict[str, Any]] = []
        if base in tuned:
            layers.append(tuned[base])
        if method in config.method_overrides:
            layers.append(config.method_overrides[method])
        elif base in config.method_overrides:
            layers.append(config.method_overrides[base])
        if base == "random" or not grid_points:
            resolved.append(_resolve(config, method, base, layers, extra={}))
            continue
        for index, point in enumerate(grid_points):
            name = f"{method}@t{index:02d}"
            resolved.append(_resolve(config, name, base, layers, extra=point))
    return resolved


def resolved_to_dict(method: ResolvedMethod) -> dict[str, Any]:
    return {
        "name": method.name,
        "base_method": method.base_method,
        "dqn": asdict(method.dqn),
        "model": asdict(method.model),
        "quantum": asdict(method.quantum),
        "gate": asdict(method.gate),
        "overrides": method.overrides,
    }


def resolved_from_dict(raw: dict[str, Any]) -> ResolvedMethod:
    return ResolvedMethod(
        name=raw["name"],
        base_method=raw["base_method"],
        dqn=DQNConfig(**raw["dqn"]),
        model=ModelConfig(**raw["model"]),
        quantum=QuantumConfig(**raw["quantum"]),
        gate=GateConfig(**raw["gate"]),
        overrides=dict(raw.get("overrides", {})),
    )


def _resolve(
    config: ExperimentConfig,
    name: str,
    base: str,
    layers: list[dict[str, Any]],
    *,
    extra: dict[str, Any],
) -> ResolvedMethod:
    sections = {
        "dqn": asdict(config.dqn),
        "model": asdict(config.model),
        "quantum": asdict(config.quantum),
        "gate": asdict(config.gate),
    }
    merged_overrides: dict[str, Any] = {}
    for layer in layers:
        for section, values in (layer or {}).items():
            if section not in sections:
                raise ValueError(f"Unknown override section '{section}' for {name}")
            sections[section].update(values or {})
            merged_overrides.setdefault(section, {}).update(values or {})
    for dotted, value in extra.items():
        section, key = dotted.split(".", 1)
        sections[section][key] = value
        merged_overrides.setdefault(section, {})[key] = value
    return ResolvedMethod(
        name=name,
        base_method=base,
        dqn=_build_section(DQNConfig, sections["dqn"], "dqn"),
        model=_build_section(ModelConfig, sections["model"], "model"),
        quantum=_build_section(QuantumConfig, sections["quantum"], "quantum"),
        gate=_build_section(GateConfig, sections["gate"], "gate"),
        overrides=merged_overrides,
    )


def _grid_points(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    if not grid:
        return []
    keys = sorted(grid)
    for key in keys:
        if "." not in key or key.split(".", 1)[0] not in SECTION_TYPES:
            raise ValueError(f"Tuning grid keys must look like 'dqn.gamma', got '{key}'")
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def _load_hparams(path: str | None, *, allow_missing: bool = False) -> dict[str, dict[str, Any]]:
    if not path:
        return {}
    hparams_path = Path(path)
    if not hparams_path.exists() and allow_missing:
        print(f"WARNING: hparams_file {path} not found yet; using base.yaml defaults for this listing.")
        return {}
    if not hparams_path.exists():
        raise FileNotFoundError(
            f"hparams_file '{path}' does not exist. Run the tuning stage and "
            "`python -m aqr_webrl.select_hparams` first, or remove hparams_file."
        )
    with hparams_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    return dict(data.get("methods", data))


def _build_section(cls, values: dict[str, Any], label: str):
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown keys in '{label}': {sorted(unknown)}")
    return cls(**values)


def _load_with_extends(path: Path, *, seen: set[Path]) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Circular 'extends' chain at {path}")
    seen.add(path)
    with path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    base = _load_with_extends((path.parent / parent), seen=seen)
    return _deep_merge(base, raw)


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _validate(config: ExperimentConfig) -> None:
    from aqr_webrl.models.factory import KNOWN_METHODS

    if config.training_mode not in {"single_task", "multi_task"}:
        raise ValueError(f"training_mode must be single_task or multi_task: {config.training_mode}")
    if config.heldout_tasks and config.training_mode != "multi_task":
        raise ValueError(
            "heldout_tasks require training_mode: multi_task (a per-task agent never "
            "sees other task families, so zero-shot transfer would be meaningless)."
        )
    for method in config.methods:
        base = method.split("@", 1)[0]
        if base not in KNOWN_METHODS:
            raise ValueError(f"Unknown method '{method}'. Known: {sorted(KNOWN_METHODS)}")
    for name in config.noise_eval:
        if name not in config.noise_conditions:
            raise ValueError(f"Unknown noise condition '{name}'")
    for budget in config.gate_budget_eval:
        if not 0.0 < float(budget) <= 1.0:
            raise ValueError("gate_budget_eval values must be in (0, 1]")


def with_seeds(config: ExperimentConfig, seeds: list[int]) -> ExperimentConfig:
    return replace(config, seeds=list(seeds))
