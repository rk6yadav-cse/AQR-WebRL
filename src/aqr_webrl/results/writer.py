"""Per-run result files for AQR-WebRL suites.

Layout::

    results/aqr/<suite_id>/
        suite.json, environment.json, configs/, tables/, figures/
        runs/<run_id>/run.json          spec, status, timings, results
        runs/<run_id>/episodes.csv      training episodes
        runs/<run_id>/training.csv      optimisation metrics (every log_interval updates)
        runs/<run_id>/evaluation.csv    every evaluation episode (checkpoint and final)
        runs/<run_id>/cost.csv          parameters, circuit calls, wall-clock, memory

One directory per run makes parallel shards safe (no two processes share a file) and
resuming trivial (a run is complete when ``run.json`` says so).
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

EPISODE_COLUMNS = [
    "run_id", "suite_id", "config_name", "method", "base_method", "seed", "task_id",
    "episode", "interactions", "reward", "learning_reward", "success", "steps",
    "censored_steps", "epsilon", "mean_candidates", "max_candidates", "no_op_rate",
    "unique_dom_states", "state_revisit_ratio", "branch_calls", "train_seconds",
]
TRAINING_COLUMNS = [
    "run_id", "method", "base_method", "seed", "interactions", "gradient_update",
    "epsilon", "td_loss", "total_loss", "mean_abs_td_error", "mean_q_value", "max_q_value",
    "std_q_value", "gradient_norm", "target_network_difference", "priority_beta",
    "mean_is_weight", "gate_mean", "open_fraction", "residual_scale",
    "branch_core_gradient_norm", "branch_core_gradient_std", "branch_mean_feature_value",
    "branch_std_feature_value", "branch_saturation_rate", "replay_size", "success_transitions",
    "train_seconds",
]
EVALUATION_COLUMNS = [
    "run_id", "suite_id", "config_name", "method", "base_method", "seed", "task_id",
    "task_split", "evaluation_condition", "condition_value", "checkpoint_step",
    "evaluation_episode", "instance_seed", "success", "reward", "steps", "censored_steps",
    "no_op_rate", "unique_dom_states", "state_revisit_ratio", "candidates_scored",
    "branch_calls", "quantum_usage_rate", "gate_threshold", "inference_latency_ms",
    "cumulative_train_seconds", "cumulative_gradient_updates", "cumulative_branch_calls",
]
COST_COLUMNS = [
    "run_id", "suite_id", "config_name", "method", "base_method", "seed", "task_id",
    "total_parameters", "encoder_parameters", "classical_head_parameters", "critic_parameters",
    "branch_parameters", "branch_projection_parameters", "branch_core_parameters",
    "branch_readout_parameters", "quantum_circuit_parameters", "gate_parameters",
    "qubits", "circuit_layers", "encoding", "entanglement", "observables", "circuit_depth",
    "rotation_gate_count", "cnot_gate_count", "measurement_count", "branch_kind",
    "train_branch_calls", "act_branch_calls", "target_branch_calls", "eval_branch_calls",
    "projected_qpu_shots_training", "train_seconds", "eval_seconds", "gradient_updates",
    "interactions", "episodes", "peak_cuda_memory_bytes", "simulator",
]


class RunWriter:
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.paths = {
            "episodes": self.run_dir / "episodes.csv",
            "training": self.run_dir / "training.csv",
            "evaluation": self.run_dir / "evaluation.csv",
            "cost": self.run_dir / "cost.csv",
        }
        self.columns = {
            "episodes": EPISODE_COLUMNS,
            "training": TRAINING_COLUMNS,
            "evaluation": EVALUATION_COLUMNS,
            "cost": COST_COLUMNS,
        }
        for name, path in self.paths.items():
            if not path.exists():
                with path.open("w", newline="", encoding="utf-8") as file:
                    csv.DictWriter(file, fieldnames=self.columns[name]).writeheader()

    def write(self, table: str, row: dict[str, Any]) -> None:
        with self.paths[table].open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.columns[table], extrasaction="ignore")
            writer.writerow({column: _plain(row.get(column, "")) for column in self.columns[table]})

    def write_many(self, table: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with self.paths[table].open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.columns[table], extrasaction="ignore")
            for row in rows:
                writer.writerow({column: _plain(row.get(column, "")) for column in self.columns[table]})

    def truncate_after(self, interactions: int) -> None:
        """Drop rows logged after a recovery point so a resumed run has no duplicates."""
        for table, key in (("episodes", "interactions"), ("training", "interactions")):
            _filter_csv(self.paths[table], lambda row: _as_float(row.get(key)) <= interactions)
        _filter_csv(
            self.paths["evaluation"],
            lambda row: row.get("evaluation_condition") == "checkpoint"
            and _as_float(row.get("checkpoint_step")) <= interactions,
        )
        _filter_csv(self.paths["cost"], lambda row: False)

    def read_meta(self) -> dict[str, Any]:
        path = self.run_dir / "run.json"
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def write_meta(self, meta: dict[str, Any]) -> None:
        path = self.run_dir / "run.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(_plain(meta), indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(path)


def environment_info(root: Path) -> dict[str, Any]:
    import gymnasium
    import miniwob
    import numpy
    import pennylane
    import selenium
    import torch

    return {
        "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "torch_cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "pennylane": pennylane.__version__,
        "gymnasium": gymnasium.__version__,
        "miniwob": getattr(miniwob, "__version__", "unknown"),
        "selenium": selenium.__version__,
        "numpy": numpy.__version__,
        "chrome": _command_version(["chrome", "--version"])
        or _registry_chrome_version(),
        "chromedriver": _command_version(["chromedriver", "--version"]),
        "git_commit": _command_version(["git", "-C", str(root), "rev-parse", "HEAD"]),
        "source_tree_sha256": source_tree_hash(root),
    }


def source_tree_hash(root: Path) -> str:
    """Hash of every tracked source/config file: the code revision when git is absent."""
    digest = hashlib.sha256()
    for folder in ("src/aqr_webrl", "src/hvqqn", "configs/aqr"):
        base = root / folder
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                digest.update(path.relative_to(root).as_posix().encode("utf-8"))
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _command_version(command: list[str]) -> str | None:
    try:
        output = subprocess.run(command, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    text = (output.stdout or output.stderr or "").strip()
    return text.splitlines()[0] if output.returncode == 0 and text else None


def _registry_chrome_version() -> str | None:
    if not sys.platform.startswith("win"):
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Google\Chrome\BLBeacon") as key:
            return "Google Chrome " + str(winreg.QueryValueEx(key, "version")[0])
    except OSError:
        return None


def _filter_csv(path: Path, keep) -> None:
    if not path.exists():
        return
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames or []
        rows = [row for row in reader if keep(row)]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("inf")


def _plain(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return str(value)
