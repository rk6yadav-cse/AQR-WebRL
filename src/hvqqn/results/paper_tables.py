from __future__ import annotations

from pathlib import Path

import pandas as pd

from hvqqn.analysis.statistics import (
    bootstrap_mean_ci,
    cliffs_delta,
    holm_correction,
    paired_permutation_p_value,
)


SUCCESS_BUDGETS = (5, 10, 15, 20)
STATISTICAL_COMPARISON_COLUMNS = [
    "task_id",
    "config_name",
    "metric",
    "vqqn_minus_gnn",
    "ci95_low",
    "ci95_high",
    "p_value",
    "effect_size_cliffs_delta",
    "paired_seed_count",
    "holm_p_value",
]
NOISE_ROBUSTNESS_COLUMNS = [
    "base_config_name",
    "task_id",
    "noise_condition",
    "mean_success_rate",
    "mean_censored_steps",
    "delta_success_vs_ideal",
    "delta_steps_vs_ideal",
    "robustness_ratio",
    "seeds",
    "episodes",
]


def build_paper_tables(results_root: Path) -> dict[str, Path]:
    results_root = Path(results_root)
    raw_dir = results_root / "raw"
    tables_dir = results_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Path] = {}
    evaluation = _with_eval_condition(_read(raw_dir / "evaluation_metrics.csv"))
    episodes = _read(raw_dir / "episode_metrics.csv")
    training = _read(raw_dir / "training_metrics.csv")
    quantum = _read(raw_dir / "quantum_metrics.csv")
    model_cost = _read(raw_dir / "model_cost_metrics.csv")

    final_evaluation = _final_evaluation(evaluation)
    if not final_evaluation.empty:
        outputs["success_rate"] = _success_rate_table(final_evaluation, tables_dir)
        outputs["success_at_budget"] = _success_at_budget_table(
            final_evaluation, tables_dir
        )
        outputs["steps_to_success"] = _steps_table(final_evaluation, tables_dir)
    if not evaluation.empty:
        outputs["training_auc"] = _evaluation_auc_table(evaluation, tables_dir)
        outputs["interactions_to_success"] = _interactions_to_success_table(
            evaluation, tables_dir
        )
    if not episodes.empty:
        outputs["online_training_summary"] = _online_training_summary_table(
            episodes, tables_dir
        )
        outputs["benchmark_complexity"] = _benchmark_complexity_table(episodes, tables_dir)
    if not training.empty:
        outputs["training_dynamics"] = _training_dynamics_table(training, tables_dir)
    if not model_cost.empty:
        outputs["model_cost"] = _model_cost_table(model_cost, tables_dir)
    if not quantum.empty:
        outputs["quantum_diagnostics"] = _quantum_table(quantum, tables_dir)
    if not evaluation.empty:
        outputs["noise_robustness"] = _noise_robustness_table(evaluation, tables_dir)
        outputs["statistical_comparison"] = _statistical_comparison_table(
            final_evaluation, tables_dir
        )
    return outputs


def _read(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def _with_eval_condition(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        return data
    data = data.copy()
    if "evaluation_condition" not in data.columns:
        data["evaluation_condition"] = "eval"
    data["evaluation_condition"] = data["evaluation_condition"].fillna("eval").astype(str)
    return data


def _final_evaluation(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty or "evaluation_condition" not in data.columns:
        return data
    final = data[data["evaluation_condition"] == "eval"].copy()
    return final if not final.empty else data.copy()


def _learning_evaluation(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        return data
    checkpoints = data[data["evaluation_condition"] == "eval_checkpoint"].copy()
    final = data[data["evaluation_condition"] == "eval"].copy()
    if checkpoints.empty:
        return final
    key_cols = ["config_name", "task_id", "algorithm", "seed"]
    checkpoint_keys = set(map(tuple, checkpoints[key_cols].drop_duplicates().values))
    final_missing = final[
        ~final[key_cols].apply(lambda row: tuple(row.values) in checkpoint_keys, axis=1)
    ]
    return pd.concat([checkpoints, final_missing], ignore_index=True)


def _success_rate_table(data: pd.DataFrame, tables_dir: Path) -> Path:
    per_seed = (
        data.groupby(["config_name", "task_id", "algorithm", "seed"], dropna=False)["success"]
        .mean()
        .reset_index()
    )
    rows = []
    for (config_name, task_id, algorithm), group in per_seed.groupby(
        ["config_name", "task_id", "algorithm"]
    ):
        values = group["success"].astype(float).tolist()
        mean, low, high = bootstrap_mean_ci(values, samples=2000, seed=0)
        rows.append(
            {
                "task_id": task_id,
                "config_name": config_name,
                "algorithm": algorithm,
                "mean_success_rate": mean,
                "std_success_rate": group["success"].std(ddof=1) if len(group) > 1 else 0.0,
                "median_success_rate": group["success"].median(),
                "ci95_low": low,
                "ci95_high": high,
                "best_success_rate": group["success"].max(),
                "seeds": len(group),
            }
        )
    output = tables_dir / "success_rate_table.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


def _success_at_budget_table(data: pd.DataFrame, tables_dir: Path) -> Path:
    rows = []
    for (config_name, task_id, algorithm, seed), group in data.groupby(
        ["config_name", "task_id", "algorithm", "seed"], dropna=False
    ):
        row = {
            "config_name": config_name,
            "task_id": task_id,
            "algorithm": algorithm,
            "seed": seed,
        }
        for budget in SUCCESS_BUDGETS:
            row[f"success_at_{budget}"] = (
                ((group["success"] == True) & (group["steps"] <= budget)).mean()
            )
        rows.append(row)
    output = tables_dir / "success_at_budget.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


def _steps_table(data: pd.DataFrame, tables_dir: Path) -> Path:
    rows = []
    for (config_name, task_id, algorithm), group in data.groupby(
        ["config_name", "task_id", "algorithm"], dropna=False
    ):
        rows.append(
            {
                "config_name": config_name,
                "task_id": task_id,
                "algorithm": algorithm,
                "median_censored_steps": group["censored_steps"].median(),
                "mean_censored_steps": group["censored_steps"].mean(),
                "success_rate": group["success"].mean(),
            }
        )
    output = tables_dir / "steps_to_success.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


def _online_training_summary_table(data: pd.DataFrame, tables_dir: Path) -> Path:
    rows = []
    for (config_name, task_id, algorithm, seed), group in data.groupby(
        ["config_name", "task_id", "algorithm", "seed"], dropna=False
    ):
        group = group.sort_values("training_interactions")
        rows.append(
            {
                "task_id": task_id,
                "config_name": config_name,
                "algorithm": algorithm,
                "seed": seed,
                "online_training_success_mean": group["success"].astype(float).mean(),
                "mean_episode_reward": group["episode_reward"].mean(),
                "mean_episode_steps": group["episode_steps"].mean(),
            }
        )
    output = tables_dir / "online_training_summary.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


def _evaluation_auc_table(data: pd.DataFrame, tables_dir: Path) -> Path:
    eval_data = _learning_evaluation(data)
    rows = []
    if eval_data.empty:
        output = tables_dir / "training_auc.csv"
        pd.DataFrame(
            columns=[
                "config_name",
                "task_id",
                "algorithm",
                "seed",
                "evaluation_auc",
                "checkpoint_count",
            ]
        ).to_csv(output, index=False)
        return output
    checkpoint_rates = (
        eval_data.groupby(
            ["config_name", "task_id", "algorithm", "seed", "checkpoint_step"],
            dropna=False,
        )["success"]
        .mean()
        .reset_index(name="success_rate")
    )
    for (config_name, task_id, algorithm, seed), group in checkpoint_rates.groupby(
        ["config_name", "task_id", "algorithm", "seed"], dropna=False
    ):
        group = group.sort_values("checkpoint_step")
        rows.append(
            {
                "config_name": config_name,
                "task_id": task_id,
                "algorithm": algorithm,
                "seed": seed,
                "evaluation_auc": group["success_rate"].mean(),
                "checkpoint_count": len(group),
                "first_checkpoint": group["checkpoint_step"].min(),
                "last_checkpoint": group["checkpoint_step"].max(),
            }
        )
    output = tables_dir / "training_auc.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


def _interactions_to_success_table(data: pd.DataFrame, tables_dir: Path) -> Path:
    thresholds = (0.5, 0.7, 0.8)
    rows = []
    eval_data = _learning_evaluation(data)
    if eval_data.empty:
        output = tables_dir / "interactions_to_success.csv"
        pd.DataFrame().to_csv(output, index=False)
        return output
    checkpoint_rates = (
        eval_data.groupby(
            ["config_name", "task_id", "algorithm", "seed", "checkpoint_step"],
            dropna=False,
        )["success"]
        .mean()
        .reset_index(name="success_rate")
    )
    for (config_name, task_id, algorithm, seed), group in checkpoint_rates.groupby(
        ["config_name", "task_id", "algorithm", "seed"], dropna=False
    ):
        group = group.sort_values("checkpoint_step")
        row = {
            "config_name": config_name,
            "task_id": task_id,
            "algorithm": algorithm,
            "seed": seed,
        }
        for threshold in thresholds:
            reached = _first_persistent_threshold(group, threshold)
            row[f"interactions_to_{int(threshold * 100)}pct"] = (
                reached if reached is not None else None
            )
        rows.append(row)
    output = tables_dir / "interactions_to_success.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


def _first_persistent_threshold(group: pd.DataFrame, threshold: float) -> float | None:
    if group.empty:
        return None
    rates = group["success_rate"].astype(float).tolist()
    steps = group["checkpoint_step"].tolist()
    for idx, rate in enumerate(rates):
        if rate < threshold:
            continue
        if idx + 1 < len(rates):
            if rates[idx + 1] >= threshold:
                return steps[idx]
        elif len(rates) == 1:
            return None
    return None


def _benchmark_complexity_table(data: pd.DataFrame, tables_dir: Path) -> Path:
    rows = []
    for (config_name, task_id), group in data.groupby(["config_name", "task_id"], dropna=False):
        rows.append(
            {
                "config_name": config_name,
                "task_id": task_id,
                "avg_action_candidates": group["mean_candidate_actions"].mean(),
                "max_action_candidates": group["max_candidate_actions"].max(),
                "avg_episode_horizon": group["episode_steps"].mean(),
                "random_success": group.loc[
                    group["algorithm"] == "random", "success"
                ].mean(),
                "avg_unique_dom_states": group["unique_dom_states"].mean(),
                "avg_state_revisit_ratio": group["state_revisit_ratio"].mean(),
            }
        )
    output = tables_dir / "benchmark_complexity.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


def _training_dynamics_table(data: pd.DataFrame, tables_dir: Path) -> Path:
    grouped = (
        data.groupby(["config_name", "task_id", "algorithm", "seed"], dropna=False)
        .agg(
            mean_td_loss=("td_loss", "mean"),
            mean_q_value=("mean_q_value", "mean"),
            max_q_value=("max_q_value", "max"),
            mean_gradient_norm=("gradient_norm", "mean"),
            mean_target_network_difference=("target_network_difference", "mean"),
            final_replay_buffer_size=("replay_buffer_size", "max"),
        )
        .reset_index()
    )
    output = tables_dir / "training_dynamics.csv"
    grouped.to_csv(output, index=False)
    return output


def _model_cost_table(data: pd.DataFrame, tables_dir: Path) -> Path:
    grouped = (
        data.groupby(["config_name", "task_id", "algorithm", "seed"], dropna=False)
        .tail(1)
        .reset_index(drop=True)
    )
    output = tables_dir / "model_cost.csv"
    grouped.to_csv(output, index=False)
    return output


def _quantum_table(data: pd.DataFrame, tables_dir: Path) -> Path:
    for column in (
        "shot_count",
        "quantum_device",
        "diff_method",
        "entanglement",
        "data_reuploading",
        "circuit_calls_since_last",
        "mean_quantum_forward_time_ms_per_call",
    ):
        if column not in data.columns:
            data[column] = None
    grouped = (
        data.groupby(
            [
                "config_name",
                "task_id",
                "algorithm",
                "seed",
                "qubits",
                "circuit_layers",
            ],
            dropna=False,
        )
        .agg(
            mean_quantum_gradient_norm=("mean_quantum_gradient_norm", "mean"),
            std_quantum_gradient_norm=("mean_quantum_gradient_norm", "std"),
            mean_expectation_value=("mean_expectation_value", "mean"),
            std_expectation_value=("std_expectation_value", "mean"),
            saturation_rate=("saturation_rate", "mean"),
            circuit_calls=("circuit_calls", "max"),
            mean_circuit_calls_since_last=("circuit_calls_since_last", "mean"),
            quantum_forward_time_ms=("quantum_forward_time_ms", "mean"),
            mean_quantum_forward_time_ms_per_call=(
                "mean_quantum_forward_time_ms_per_call",
                "mean",
            ),
            circuit_depth=("circuit_depth", "max"),
            rotation_gate_count=("rotation_gate_count", "max"),
            cnot_gate_count=("cnot_gate_count", "max"),
            measurement_count=("measurement_count", "max"),
            shot_count=("shot_count", "first"),
            quantum_device=("quantum_device", "first"),
            diff_method=("diff_method", "first"),
            entanglement=("entanglement", "first"),
            data_reuploading=("data_reuploading", "first"),
        )
        .reset_index()
    )
    output = tables_dir / "quantum_diagnostics.csv"
    grouped.to_csv(output, index=False)
    return output


def _noise_robustness_table(data: pd.DataFrame, tables_dir: Path) -> Path:
    subset = data[
        (data["algorithm"] == "vqqn_dqn")
        & (data["evaluation_condition"].str.startswith("noise_"))
    ].copy()
    output = tables_dir / "noise_robustness.csv"
    if subset.empty:
        pd.DataFrame(columns=NOISE_ROBUSTNESS_COLUMNS).to_csv(output, index=False)
        return output

    subset["config_name"] = subset["config_name"].fillna("").astype(str)
    subset["base_config_name"] = subset["config_name"]
    subset["noise_condition"] = subset["evaluation_condition"].str.replace(
        "noise_", "", n=1, regex=False
    )
    per_seed = (
        subset.groupby(
            ["base_config_name", "task_id", "noise_condition", "seed"],
            dropna=False,
        )
        .agg(
            success_rate=("success", "mean"),
            mean_censored_steps=("censored_steps", "mean"),
            episodes=("evaluation_episode", "count"),
        )
        .reset_index()
    )
    ideal = per_seed[per_seed["noise_condition"] == "ideal"][
        [
            "base_config_name",
            "task_id",
            "seed",
            "success_rate",
            "mean_censored_steps",
        ]
    ].rename(
        columns={
            "success_rate": "ideal_success_rate",
            "mean_censored_steps": "ideal_censored_steps",
        }
    )
    merged = per_seed.merge(
        ideal,
        on=["base_config_name", "task_id", "seed"],
        how="left",
    )
    rows = []
    for (base_config, task_id, condition), group in merged.groupby(
        ["base_config_name", "task_id", "noise_condition"], dropna=False
    ):
        success = group["success_rate"].astype(float)
        ideal_success = group["ideal_success_rate"].astype(float)
        steps = group["mean_censored_steps"].astype(float)
        ideal_steps = group["ideal_censored_steps"].astype(float)
        ideal_mean = ideal_success.mean()
        rows.append(
            {
                "base_config_name": base_config,
                "task_id": task_id,
                "noise_condition": condition,
                "mean_success_rate": success.mean(),
                "mean_censored_steps": steps.mean(),
                "delta_success_vs_ideal": ideal_mean - success.mean(),
                "delta_steps_vs_ideal": steps.mean() - ideal_steps.mean(),
                "robustness_ratio": success.mean() / ideal_mean
                if ideal_mean and not pd.isna(ideal_mean)
                else None,
                "seeds": group["seed"].nunique(),
                "episodes": group["episodes"].sum(),
            }
        )
    pd.DataFrame(rows, columns=NOISE_ROBUSTNESS_COLUMNS).to_csv(output, index=False)
    return output


def _statistical_comparison_table(data: pd.DataFrame, tables_dir: Path) -> Path:
    per_seed = (
        data.groupby(["config_name", "task_id", "algorithm", "seed"], dropna=False)
        .agg(success_rate=("success", "mean"), mean_censored_steps=("censored_steps", "mean"))
        .reset_index()
    )
    rows = []
    for (config_name, task_id), group in per_seed.groupby(
        ["config_name", "task_id"], dropna=False
    ):
        pivot_success = group.pivot(index="seed", columns="algorithm", values="success_rate")
        pivot_steps = group.pivot(index="seed", columns="algorithm", values="mean_censored_steps")
        if {"vqqn_dqn", "gnn_dqn"} <= set(pivot_success.columns):
            paired = pivot_success[["vqqn_dqn", "gnn_dqn"]].dropna()
            diff = paired["vqqn_dqn"] - paired["gnn_dqn"]
            mean, low, high = bootstrap_mean_ci(diff.tolist(), samples=2000, seed=1)
            rows.append(
                {
                    "task_id": task_id,
                    "config_name": config_name,
                    "metric": "success_rate",
                    "vqqn_minus_gnn": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "p_value": paired_permutation_p_value(diff.tolist(), seed=1),
                    "effect_size_cliffs_delta": cliffs_delta(
                        paired["vqqn_dqn"].tolist(),
                        paired["gnn_dqn"].tolist(),
                    ),
                    "paired_seed_count": len(diff),
                }
            )
        if {"vqqn_dqn", "gnn_dqn"} <= set(pivot_steps.columns):
            paired = pivot_steps[["vqqn_dqn", "gnn_dqn"]].dropna()
            diff = paired["vqqn_dqn"] - paired["gnn_dqn"]
            mean, low, high = bootstrap_mean_ci(diff.tolist(), samples=2000, seed=2)
            rows.append(
                {
                    "task_id": task_id,
                    "config_name": config_name,
                    "metric": "censored_steps",
                    "vqqn_minus_gnn": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "p_value": paired_permutation_p_value(diff.tolist(), seed=2),
                    "effect_size_cliffs_delta": cliffs_delta(
                        paired["vqqn_dqn"].tolist(),
                        paired["gnn_dqn"].tolist(),
                    ),
                    "paired_seed_count": len(diff),
                }
            )
    output = tables_dir / "statistical_comparison.csv"
    frame = pd.DataFrame(rows, columns=STATISTICAL_COMPARISON_COLUMNS[:-1])
    if not frame.empty:
        frame["holm_p_value"] = holm_correction(frame["p_value"].astype(float).tolist())
    else:
        frame = pd.DataFrame(columns=STATISTICAL_COMPARISON_COLUMNS)
    frame.to_csv(output, index=False)
    return output
