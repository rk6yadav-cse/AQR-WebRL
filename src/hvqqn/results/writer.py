from __future__ import annotations

import csv
import json
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium
import miniwob
import numpy as np
import pennylane as qml
import torch


EPISODE_COLUMNS = [
    "run_id",
    "config_name",
    "task_id",
    "algorithm",
    "seed",
    "episode_id",
    "training_interactions",
    "episode_reward",
    "terminal_reward",
    "success",
    "episode_steps",
    "censored_steps_to_success",
    "wall_clock_seconds",
    "unique_dom_states",
    "state_revisit_ratio",
    "valid_action_count",
    "invalid_action_count",
    "no_op_action_count",
    "mean_candidate_actions",
    "max_candidate_actions",
]

TRAINING_COLUMNS = [
    "run_id",
    "config_name",
    "task_id",
    "algorithm",
    "seed",
    "env_step",
    "gradient_update",
    "epsilon",
    "td_loss",
    "mean_abs_td_error",
    "mean_q_value",
    "max_q_value",
    "std_q_value",
    "gradient_norm",
    "target_network_difference",
    "replay_buffer_size",
    "learning_rate",
    "wall_clock_seconds",
]

QUANTUM_COLUMNS = [
    "run_id",
    "config_name",
    "task_id",
    "algorithm",
    "seed",
    "gradient_update",
    "qubits",
    "circuit_layers",
    "circuit_depth",
    "rotation_gate_count",
    "cnot_gate_count",
    "measurement_count",
    "shot_count",
    "quantum_device",
    "diff_method",
    "entanglement",
    "data_reuploading",
    "mean_quantum_gradient_norm",
    "std_quantum_gradient_norm",
    "mean_expectation_value",
    "std_expectation_value",
    "saturation_rate",
    "circuit_calls",
    "circuit_calls_since_last",
    "quantum_forward_time_ms",
    "mean_quantum_forward_time_ms_per_call",
]

EVALUATION_COLUMNS = [
    "run_id",
    "config_name",
    "task_id",
    "algorithm",
    "seed",
    "evaluation_condition",
    "checkpoint_step",
    "evaluation_episode",
    "success",
    "reward",
    "steps",
    "censored_steps",
    "unique_dom_states",
    "state_revisit_ratio",
    "no_op_rate",
    "valid_action_rate",
    "inference_latency_ms",
]

MODEL_COST_COLUMNS = [
    "run_id",
    "config_name",
    "task_id",
    "algorithm",
    "seed",
    "encoder_parameters",
    "critic_parameters",
    "total_parameters",
    "qubits",
    "circuit_layers",
    "circuit_depth",
    "rotation_gate_count",
    "cnot_gate_count",
    "measurement_count",
    "shot_count",
    "quantum_device",
    "diff_method",
    "entanglement",
    "data_reuploading",
    "circuit_calls",
    "training_time_seconds",
    "peak_cuda_memory_bytes",
]


class PaperResultWriter:
    """Append-only writer for canonical paper result files."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.raw_dir = self.root / "raw"
        self.tables_dir = self.root / "tables"
        self.configs_dir = self.root / "configs"
        self.artifacts_dir = self.root / "artifacts"
        for directory in (
            self.raw_dir,
            self.tables_dir,
            self.configs_dir,
            self.artifacts_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        self._ensure_files()

    @property
    def episode_path(self) -> Path:
        return self.raw_dir / "episode_metrics.csv"

    @property
    def training_path(self) -> Path:
        return self.raw_dir / "training_metrics.csv"

    @property
    def quantum_path(self) -> Path:
        return self.raw_dir / "quantum_metrics.csv"

    @property
    def evaluation_path(self) -> Path:
        return self.raw_dir / "evaluation_metrics.csv"

    @property
    def model_cost_path(self) -> Path:
        return self.raw_dir / "model_cost_metrics.csv"

    def write_episode(self, row: dict[str, Any]) -> None:
        self._append(self.episode_path, EPISODE_COLUMNS, row)

    def write_training(self, row: dict[str, Any]) -> None:
        self._append(self.training_path, TRAINING_COLUMNS, row)

    def write_quantum(self, row: dict[str, Any]) -> None:
        self._append(self.quantum_path, QUANTUM_COLUMNS, row)

    def write_evaluation(self, row: dict[str, Any]) -> None:
        self._append(self.evaluation_path, EVALUATION_COLUMNS, row)

    def write_model_cost(self, row: dict[str, Any]) -> None:
        self._append(self.model_cost_path, MODEL_COST_COLUMNS, row)

    def has_run_rows(self, run_id: str) -> bool:
        return any(self._path_has_run_rows(path, run_id) for path in self._raw_paths())

    def prune_run_rows(self, run_id: str) -> dict[str, int]:
        """Archive and remove raw rows for a stale incomplete run id."""
        removed: dict[str, int] = {}
        for path in self._raw_paths():
            count = self._prune_path_rows(path, run_id)
            if count:
                removed[path.name] = count
        return removed

    def copy_config(self, path: Path, *, label: str) -> Path:
        target = self.configs_dir / f"{label}_{Path(path).name}"
        shutil.copy2(path, target)
        return target

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        with (self.root / "manifest.json").open("w", encoding="utf-8") as file:
            json.dump(_jsonable(manifest), file, indent=2, sort_keys=True)

    def write_environment_info(self) -> None:
        info = {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "torch": torch.__version__,
            "torch_cuda_available": torch.cuda.is_available(),
            "torch_cuda_version": torch.version.cuda,
            "cuda_device_count": torch.cuda.device_count(),
            "cuda_devices": [
                torch.cuda.get_device_name(idx)
                for idx in range(torch.cuda.device_count())
            ],
            "pennylane": qml.__version__,
            "gymnasium": gymnasium.__version__,
            "miniwob": getattr(miniwob, "__version__", "unknown"),
            "numpy": np.__version__,
        }
        with (self.root / "environment_info.json").open("w", encoding="utf-8") as file:
            json.dump(_jsonable(info), file, indent=2, sort_keys=True)

    def _ensure_files(self) -> None:
        for path, columns in (
            (self.episode_path, EPISODE_COLUMNS),
            (self.training_path, TRAINING_COLUMNS),
            (self.quantum_path, QUANTUM_COLUMNS),
            (self.evaluation_path, EVALUATION_COLUMNS),
            (self.model_cost_path, MODEL_COST_COLUMNS),
        ):
            if path.exists() and _existing_header(path) != columns:
                backup = path.with_suffix(
                    f".backup_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}"
                )
                path.rename(backup)
            if not path.exists():
                with path.open("w", newline="", encoding="utf-8") as file:
                    csv.DictWriter(file, fieldnames=columns).writeheader()

    def _append(self, path: Path, columns: list[str], row: dict[str, Any]) -> None:
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
            writer.writerow({column: _jsonable(row.get(column, "")) for column in columns})

    def _raw_paths(self) -> tuple[Path, ...]:
        return (
            self.episode_path,
            self.training_path,
            self.quantum_path,
            self.evaluation_path,
            self.model_cost_path,
        )

    def _path_has_run_rows(self, path: Path, run_id: str) -> bool:
        if not path.exists() or path.stat().st_size == 0:
            return False
        with path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if "run_id" not in (reader.fieldnames or []):
                return False
            return any(row.get("run_id") == run_id for row in reader)

    def _prune_path_rows(self, path: Path, run_id: str) -> int:
        if not path.exists() or path.stat().st_size == 0:
            return 0
        with path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            fieldnames = reader.fieldnames
            if not fieldnames or "run_id" not in fieldnames:
                return 0
            rows = list(reader)
        kept = [row for row in rows if row.get("run_id") != run_id]
        removed = len(rows) - len(kept)
        if removed == 0:
            return 0
        backup = path.with_suffix(
            f".pruned_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}"
        )
        shutil.copy2(path, backup)
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(kept)
        return removed


def make_run_id(
    *,
    suite_id: str,
    config_name: str,
    task_id: str,
    algorithm: str,
    seed: int,
) -> str:
    task = task_id.replace("miniwob/", "").replace("-", "_").replace("/", "_")
    config = config_name.replace("-", "_").replace(" ", "_")
    return f"{suite_id}_{config}_{algorithm}_{task}_seed{seed}"


def _existing_header(path: Path) -> list[str] | None:
    try:
        with path.open("r", newline="", encoding="utf-8") as file:
            return next(csv.reader(file), None)
    except OSError:
        return None


def _jsonable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return str(value)
