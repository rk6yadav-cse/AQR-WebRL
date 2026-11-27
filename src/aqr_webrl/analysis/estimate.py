"""Compute estimate for a suite (``--dry-run``), optionally calibrated by a finished suite."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from aqr_webrl.config import ExperimentConfig
from aqr_webrl.models.factory import KNOWN_METHODS

# Measured 2026-09-24 on the development laptop (RTX 4070 laptop GPU, Core Ultra 22-thread
# CPU, headless Chrome), base.yaml settings, two shards running concurrently
# (results/aqr/benchmark_timing). Refined automatically by --calibrate-from.
DEFAULT_SECONDS_PER_INTERACTION = {"classical": 0.081, "fourier": 0.082, "vqqn": 0.122}
DEFAULT_SECONDS_PER_EVAL_EPISODE = 0.22


def _kind(base_method: str) -> str:
    branch = KNOWN_METHODS.get(base_method, {}).get("branch")
    return branch or "classical"


def _calibration(suite_root: Path | None) -> tuple[dict[str, float], float | None]:
    if suite_root is None:
        return {}, None
    per_method: dict[str, list[float]] = defaultdict(list)
    eval_rates: list[float] = []
    for meta_path in Path(suite_root).glob("runs/*/run.json"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("status") != "complete" or not meta.get("interactions"):
            continue
        base = (meta.get("method") or {}).get("base_method")
        per_method[base].append(meta["train_seconds"] / meta["interactions"])
        evaluation = meta_path.parent / "evaluation.csv"
        if evaluation.exists():
            episodes = max(1, sum(1 for _ in evaluation.open(encoding="utf-8")) - 1)
            eval_rates.append((meta.get("eval_seconds") or 0.0) / episodes)
    rates = {method: sum(values) / len(values) for method, values in per_method.items() if values}
    eval_rate = sum(eval_rates) / len(eval_rates) if eval_rates else None
    return rates, eval_rate


def estimate_seconds(run, config: ExperimentConfig, rates: dict[str, float], eval_rate: float) -> float:
    base = run.method.base_method
    tasks = len(run.train_tasks) + len(run.heldout_tasks)
    checkpoints = config.train_interactions // config.eval_interval if config.eval_interval > 0 else 0
    eval_episodes = tasks * (
        checkpoints * config.checkpoint_eval_episodes
        + (config.random_eval_episodes or config.eval_episodes if base == "random" else config.eval_episodes)
        + len([p for p in config.perturbation_eval if p != "none"]) * config.perturbation_eval_episodes
    )
    if KNOWN_METHODS[base]["branch"] == "vqqn":
        eval_episodes += tasks * len(config.noise_eval) * config.noise_eval_episodes
    if base.startswith("aqr"):
        eval_episodes += tasks * len(config.gate_budget_eval) * config.gate_eval_episodes
    if base == "random":
        return eval_episodes * eval_rate
    per_interaction = rates.get(base)
    if per_interaction is None:
        same_kind = [rate for method, rate in rates.items() if _kind(method) == _kind(base)]
        per_interaction = sum(same_kind) / len(same_kind) if same_kind else DEFAULT_SECONDS_PER_INTERACTION[_kind(base)]
    return config.train_interactions * per_interaction + eval_episodes * eval_rate


def print_estimate(runs, config: ExperimentConfig, *, calibrate_from: Path | None, num_shards: int = 1) -> None:
    rates, eval_rate = _calibration(calibrate_from)
    eval_rate = eval_rate or DEFAULT_SECONDS_PER_EVAL_EPISODE
    per_method: dict[str, float] = defaultdict(float)
    counts: Counter = Counter()
    for run in runs:
        per_method[run.method.name] += estimate_seconds(run, config, rates, eval_rate)
        counts[run.method.name] += 1
    total = sum(per_method.values())
    source = f"calibrated from {calibrate_from}" if rates else "default rates (calibrate with --calibrate-from <smoke suite>)"
    print(f"{len(runs)} runs; estimate {source}")
    for method in sorted(per_method):
        print(f"  {method:34s} runs={counts[method]:4d}  ~{per_method[method] / 3600:8.1f} h")
    print(f"  {'TOTAL (sequential)':34s}            ~{total / 3600:8.1f} h  (~{total / 86400:.1f} days)")
    if num_shards > 1:
        print(f"  with {num_shards} parallel shards          ~{total / 3600 / num_shards:8.1f} h wall-clock")
