"""Build the AQR-WebRL paper tables from per-run CSV files (plan section 9).

Every table is regenerated from raw run files, so tables can be rebuilt at any point
(``python -m aqr_webrl.tables --suite-root results/aqr/<suite>``).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from aqr_webrl.analysis.stats import (
    bootstrap_ci,
    cliffs_delta,
    hierarchical_bootstrap_ci,
    holm,
    minimum_attainable_p,
    sign_flip_p_value,
)
from aqr_webrl.config import Contrast, ExperimentConfig

KEY = ["base_method", "method"]


def load_suite(suite_root: Path) -> dict[str, pd.DataFrame]:
    frames: dict[str, list[pd.DataFrame]] = {name: [] for name in ("episodes", "training", "evaluation", "cost")}
    metas = []
    for run_dir in sorted((suite_root / "runs").glob("*")):
        meta_path = run_dir / "run.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            metas.append(
                {
                    "run_id": meta.get("run_id", run_dir.name),
                    "method": (meta.get("method") or {}).get("name"),
                    "base_method": (meta.get("method") or {}).get("base_method"),
                    "seed": meta.get("seed"),
                    "status": meta.get("status"),
                    "train_tasks": ";".join(meta.get("train_tasks", [])),
                    "train_seconds": meta.get("train_seconds"),
                    "eval_seconds": meta.get("eval_seconds"),
                    "interactions": meta.get("interactions"),
                    "failures": len(meta.get("failures", [])),
                    "overrides": json.dumps((meta.get("method") or {}).get("overrides", {}), sort_keys=True),
                }
            )
        for name in frames:
            path = run_dir / f"{name}.csv"
            if path.exists() and path.stat().st_size > 0:
                frame = pd.read_csv(path)
                if not frame.empty:
                    frames[name].append(frame)
    data = {name: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame() for name, parts in frames.items()}
    data["runs"] = pd.DataFrame(metas)
    evaluation = data["evaluation"]
    if not evaluation.empty:
        evaluation["success"] = evaluation["success"].astype(str).str.lower().isin({"true", "1", "1.0"}).astype(float)
        evaluation["condition_value"] = evaluation["condition_value"].fillna("").astype(str)
    return data


def build_tables(suite_root: Path, config: ExperimentConfig | None = None, *, plots: bool = True) -> dict[str, Path]:
    suite_root = Path(suite_root)
    tables = suite_root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    data = load_suite(suite_root)
    outputs: dict[str, Path] = {}

    def save(name: str, frame: pd.DataFrame) -> None:
        path = tables / f"{name}.csv"
        frame.to_csv(path, index=False)
        outputs[name] = path

    runs = data["runs"]
    if not runs.empty:
        save("run_status", runs)
    evaluation = data["evaluation"]
    if not evaluation.empty:
        final = evaluation[evaluation["evaluation_condition"] == "final"]
        per_seed = _per_seed(final)
        save("success_by_task", _success_by_task(per_seed, final))
        save("steps_to_success", _steps(final))
        save("success_at_budget", _success_at_budget(final))
        macro = _macro(per_seed)
        save("macro_success", _summarize(macro, ["split"] + KEY, "macro_success"))
        auc = _auc(evaluation)
        if not auc.empty:
            save("learning_auc", _summarize(auc, ["task_id", "task_split"] + KEY, "auc"))
            save("learning_curves", _learning_curves(evaluation))
            save("equal_compute", _equal_compute(evaluation))
        if config is not None:
            primary, secondary = _contrasts(config, per_seed, auc)
            if not primary.empty:
                save("primary_contrast", primary)
            if not secondary.empty:
                save("secondary_contrasts", secondary)
        save("generalization", _generalization(evaluation, per_seed))
        save("noise_robustness", _conditioned_delta(evaluation, "noise", reference="ideal"))
        save("gate_tradeoff", _gate_tradeoff(evaluation))
        shortlist = evaluation[evaluation["evaluation_condition"] == "shortlist_recall"]
        if not shortlist.empty:
            save("shortlist_recall", shortlist[["run_id", "method", "seed", "task_id", "condition_value"]].drop_duplicates())
    cost = data["cost"]
    if not cost.empty:
        save("model_cost", _model_cost(cost))
        save("circuit_ablation", _circuit_ablation(cost, evaluation, data["training"]))
    training = data["training"]
    if not training.empty:
        save("training_dynamics", _training_dynamics(training))
        save("quantum_diagnostics", _quantum_diagnostics(training))
    episodes = data["episodes"]
    if not episodes.empty or not evaluation.empty:
        save("benchmark_complexity", _complexity(episodes, evaluation))
    environment = suite_root / "environment.json"
    reproducibility = {
        "environment": json.loads(environment.read_text(encoding="utf-8")) if environment.exists() else {},
        "runs_total": int(len(runs)),
        "runs_complete": int((runs["status"] == "complete").sum()) if not runs.empty else 0,
        "runs_with_failures": int((runs["failures"] > 0).sum()) if not runs.empty else 0,
    }
    path = tables / "reproducibility.json"
    path.write_text(json.dumps(reproducibility, indent=2), encoding="utf-8")
    outputs["reproducibility"] = path
    if plots:
        try:
            from aqr_webrl.analysis.plots import build_figures

            build_figures(suite_root, data)
        except Exception as exc:  # figures must never block tables
            print(f"Figure generation skipped: {exc!r}")
    return outputs


def _per_seed(final: pd.DataFrame) -> pd.DataFrame:
    return (
        final.groupby(["task_id", "task_split"] + KEY + ["seed"], dropna=False)
        .agg(success=("success", "mean"), episodes=("success", "size"), censored_steps=("censored_steps", "mean"))
        .reset_index()
    )


def _summarize(frame: pd.DataFrame, by: list[str], column: str) -> pd.DataFrame:
    rows = []
    for key, group in frame.groupby(by, dropna=False):
        values = group[column].astype(float).to_numpy()
        mean, low, high = bootstrap_ci(values, seed=1)
        rows.append(
            {
                **dict(zip(by, key if isinstance(key, tuple) else (key,))),
                f"mean_{column}": mean,
                f"std_{column}": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                f"median_{column}": float(np.median(values)),
                f"iqr_{column}": float(np.subtract(*np.percentile(values, [75, 25]))) if len(values) else float("nan"),
                "ci95_low": low,
                "ci95_high": high,
                "seeds": int(group["seed"].nunique()) if "seed" in group else len(values),
            }
        )
    return pd.DataFrame(rows)


def _success_by_task(per_seed: pd.DataFrame, final: pd.DataFrame) -> pd.DataFrame:
    table = _summarize(per_seed, ["task_id", "task_split"] + KEY, "success")
    hier = []
    for key, group in final.groupby(["task_id", "task_split"] + KEY, dropna=False):
        outcomes = [g["success"].to_numpy() for _, g in group.groupby("seed")]
        _, low, high = hierarchical_bootstrap_ci(outcomes, samples=2000, seed=2)
        hier.append({**dict(zip(["task_id", "task_split"] + KEY, key)), "hier_ci95_low": low, "hier_ci95_high": high})
    return table.merge(pd.DataFrame(hier), on=["task_id", "task_split"] + KEY, how="left") if hier else table


def _steps(final: pd.DataFrame) -> pd.DataFrame:
    return (
        final.groupby(["task_id", "task_split"] + KEY, dropna=False)
        .agg(
            mean_censored_steps=("censored_steps", "mean"),
            median_censored_steps=("censored_steps", "median"),
            success_rate=("success", "mean"),
            mean_no_op_rate=("no_op_rate", "mean"),
            mean_revisit_ratio=("state_revisit_ratio", "mean"),
            mean_latency_ms=("inference_latency_ms", "mean"),
        )
        .reset_index()
    )


def _success_at_budget(final: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, group in final.groupby(["task_id"] + KEY + ["seed"], dropna=False):
        row = dict(zip(["task_id"] + KEY + ["seed"], key))
        for budget in (2, 5, 10, 15, 20):
            row[f"success_at_{budget}"] = float(((group["success"] > 0) & (group["steps"] <= budget)).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _macro(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split, split_frame in per_seed.groupby("task_split"):
        tasks = set(split_frame["task_id"])
        for key, group in split_frame.groupby(KEY + ["seed"], dropna=False):
            if set(group["task_id"]) != tasks:
                continue  # macro averages need every task for that seed
            rows.append({"split": split, **dict(zip(KEY + ["seed"], key)), "macro_success": group["success"].mean()})
    return pd.DataFrame(rows, columns=["split"] + KEY + ["seed", "macro_success"])


def _auc(evaluation: pd.DataFrame) -> pd.DataFrame:
    checkpoints = evaluation[evaluation["evaluation_condition"] == "checkpoint"]
    if checkpoints.empty:
        return pd.DataFrame()
    rates = (
        checkpoints.groupby(["task_id", "task_split"] + KEY + ["seed", "checkpoint_step"], dropna=False)["success"]
        .mean()
        .reset_index()
    )
    return (
        rates.groupby(["task_id", "task_split"] + KEY + ["seed"], dropna=False)["success"]
        .mean()
        .reset_index(name="auc")
    )


def _learning_curves(evaluation: pd.DataFrame) -> pd.DataFrame:
    checkpoints = evaluation[evaluation["evaluation_condition"] == "checkpoint"]
    per_seed = (
        checkpoints.groupby(["task_id", "task_split"] + KEY + ["seed", "checkpoint_step"], dropna=False)
        .agg(success=("success", "mean"), train_seconds=("cumulative_train_seconds", "max"))
        .reset_index()
    )
    rows = []
    for key, group in per_seed.groupby(["task_id", "task_split"] + KEY + ["checkpoint_step"], dropna=False):
        mean, low, high = bootstrap_ci(group["success"], samples=2000, seed=3)
        rows.append(
            {
                **dict(zip(["task_id", "task_split"] + KEY + ["checkpoint_step"], key)),
                "mean_success": mean,
                "ci95_low": low,
                "ci95_high": high,
                "mean_train_seconds": group["train_seconds"].mean(),
                "seeds": group["seed"].nunique(),
            }
        )
    return pd.DataFrame(rows)


def _equal_compute(evaluation: pd.DataFrame) -> pd.DataFrame:
    """Success at the largest checkpoint every method reached within a common wall-clock budget."""
    checkpoints = evaluation[evaluation["evaluation_condition"] == "checkpoint"]
    per_seed = (
        checkpoints.groupby(["task_id"] + KEY + ["seed", "checkpoint_step"], dropna=False)
        .agg(success=("success", "mean"), seconds=("cumulative_train_seconds", "max"))
        .reset_index()
    )
    rows = []
    for task_id, task_frame in per_seed.groupby("task_id"):
        totals = task_frame.groupby(KEY + ["seed"])["seconds"].max().groupby(level=[0, 1]).median()
        if totals.empty:
            continue
        budget = float(totals.min())
        for key, group in task_frame.groupby(KEY, dropna=False):
            per_seed_success = []
            for _, seed_frame in group.groupby("seed"):
                within = seed_frame[seed_frame["seconds"] <= budget]
                if not within.empty:
                    per_seed_success.append(within.sort_values("checkpoint_step")["success"].iloc[-1])
            mean, low, high = bootstrap_ci(per_seed_success, seed=4)
            rows.append(
                {
                    "task_id": task_id,
                    **dict(zip(KEY, key)),
                    "budget_train_seconds": budget,
                    "success_at_budget": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "seeds": len(per_seed_success),
                }
            )
    return pd.DataFrame(rows)


def _contrast_values(metric: str, per_seed: pd.DataFrame, auc: pd.DataFrame, method: str) -> pd.Series:
    def pick(frame: pd.DataFrame) -> pd.DataFrame:
        return frame[(frame["method"] == method) | (frame["base_method"] == method)]

    if metric in {"macro_success", "heldout_macro_success"}:
        split = "heldout" if metric.startswith("heldout") else "train"
        macro = _macro(per_seed)
        chosen = pick(macro[macro["split"] == split])
        return chosen.set_index("seed")["macro_success"]
    if metric == "macro_auc" and not auc.empty:
        chosen = pick(auc[auc["task_split"] == "train"])
        return chosen.groupby("seed")["auc"].mean()
    if metric.startswith("success:"):
        task = metric.split(":", 1)[1]
        chosen = pick(per_seed[per_seed["task_id"] == task])
        return chosen.set_index("seed")["success"]
    return pd.Series(dtype=float)


def _contrast_row(contrast: Contrast, per_seed, auc) -> dict:
    treatment = _contrast_values(contrast.metric, per_seed, auc, contrast.treatment)
    control = _contrast_values(contrast.metric, per_seed, auc, contrast.control)
    paired = pd.concat([treatment.rename("t"), control.rename("c")], axis=1).dropna()
    diff = (paired["t"] - paired["c"]).to_numpy()
    mean, low, high = bootstrap_ci(diff, seed=5)
    return {
        "treatment": contrast.treatment,
        "control": contrast.control,
        "metric": contrast.metric,
        "alternative": contrast.alternative,
        "paired_seeds": len(diff),
        "treatment_mean": float(paired["t"].mean()) if len(paired) else float("nan"),
        "control_mean": float(paired["c"].mean()) if len(paired) else float("nan"),
        "mean_difference": mean,
        "ci95_low": low,
        "ci95_high": high,
        "p_value": sign_flip_p_value(diff, alternative=contrast.alternative) if len(diff) else float("nan"),
        "min_attainable_p": minimum_attainable_p(len(diff), contrast.alternative),
        "cliffs_delta": cliffs_delta(paired["t"], paired["c"]) if len(paired) else float("nan"),
    }


def _contrasts(config: ExperimentConfig, per_seed: pd.DataFrame, auc: pd.DataFrame):
    primary = pd.DataFrame([_contrast_row(config.primary_contrast, per_seed, auc)]) if config.primary_contrast else pd.DataFrame()
    secondary = pd.DataFrame([_contrast_row(c, per_seed, auc) for c in config.secondary_contrasts])
    if not secondary.empty:
        valid = secondary["p_value"].notna()
        secondary.loc[valid, "holm_p_value"] = holm(secondary.loc[valid, "p_value"].tolist())
    return primary, secondary


def _generalization(evaluation: pd.DataFrame, per_seed: pd.DataFrame) -> pd.DataFrame:
    perturbed = _conditioned_delta(evaluation, "perturbation", reference=None)
    heldout = per_seed[per_seed["task_split"] == "heldout"]
    if not heldout.empty:
        summary = _summarize(heldout, ["task_id", "task_split"] + KEY, "success")
        summary["evaluation_condition"] = "heldout_task"
        perturbed = pd.concat([perturbed, summary], ignore_index=True)
    return perturbed


def _conditioned_delta(evaluation: pd.DataFrame, condition: str, reference: str | None) -> pd.DataFrame:
    """Success under each condition value and its paired (per seed) change vs the reference.

    ``reference=None`` compares against the clean ``final`` evaluation.
    """
    subset = evaluation[evaluation["evaluation_condition"] == condition]
    if subset.empty:
        return pd.DataFrame()
    per_seed = (
        subset.groupby(["task_id", "task_split"] + KEY + ["seed", "condition_value"], dropna=False)
        .agg(success=("success", "mean"), steps=("censored_steps", "mean"))
        .reset_index()
    )
    if reference is None:
        base = _per_seed(evaluation[evaluation["evaluation_condition"] == "final"])
        base = base.rename(columns={"success": "reference_success", "censored_steps": "reference_steps"})
        base = base[["task_id", "task_split"] + KEY + ["seed", "reference_success", "reference_steps"]]
    else:
        base = per_seed[per_seed["condition_value"] == reference].rename(
            columns={"success": "reference_success", "steps": "reference_steps"}
        )[["task_id", "task_split"] + KEY + ["seed", "reference_success", "reference_steps"]]
    merged = per_seed.merge(base, on=["task_id", "task_split"] + KEY + ["seed"], how="left")
    rows = []
    for key, group in merged.groupby(["task_id", "task_split"] + KEY + ["condition_value"], dropna=False):
        delta = (group["success"] - group["reference_success"]).dropna()
        mean, low, high = bootstrap_ci(group["success"], seed=6)
        d_mean, d_low, d_high = bootstrap_ci(delta, seed=7) if len(delta) else (float("nan"),) * 3
        reference_mean = group["reference_success"].mean()
        rows.append(
            {
                **dict(zip(["task_id", "task_split"] + KEY + ["condition_value"], key)),
                "evaluation_condition": condition,
                "mean_success": mean,
                "ci95_low": low,
                "ci95_high": high,
                "reference_success": reference_mean,
                "delta_success": d_mean,
                "delta_ci95_low": d_low,
                "delta_ci95_high": d_high,
                "delta_steps": (group["steps"] - group["reference_steps"]).mean(),
                "robustness_ratio": mean / reference_mean if reference_mean else float("nan"),
                "seeds": group["seed"].nunique(),
            }
        )
    return pd.DataFrame(rows)


def _gate_tradeoff(evaluation: pd.DataFrame) -> pd.DataFrame:
    subset = evaluation[evaluation["evaluation_condition"].isin(["gate_budget", "final"])]
    adaptive = subset[subset["base_method"].astype(str).str.startswith("aqr")]
    if adaptive.empty:
        return pd.DataFrame()
    adaptive = adaptive.assign(
        budget=np.where(adaptive["evaluation_condition"] == "final", "default_threshold", adaptive["condition_value"])
    )
    per_seed = (
        adaptive.groupby(["task_id"] + KEY + ["budget", "seed"], dropna=False)
        .agg(
            success=("success", "mean"),
            branch_calls=("branch_calls", "sum"),
            scored=("candidates_scored", "sum"),
            latency=("inference_latency_ms", "mean"),
        )
        .reset_index()
    )
    rows = []
    for key, group in per_seed.groupby(["task_id"] + KEY + ["budget"], dropna=False):
        mean, low, high = bootstrap_ci(group["success"], seed=8)
        rows.append(
            {
                **dict(zip(["task_id"] + KEY + ["budget"], key)),
                "mean_success": mean,
                "ci95_low": low,
                "ci95_high": high,
                "measured_quantum_usage": group["branch_calls"].sum() / max(1, group["scored"].sum()),
                "branch_calls_per_episode_seed": group["branch_calls"].mean(),
                "mean_latency_ms": group["latency"].mean(),
                "seeds": group["seed"].nunique(),
            }
        )
    return pd.DataFrame(rows)


def _model_cost(cost: pd.DataFrame) -> pd.DataFrame:
    numeric = cost.select_dtypes(include="number").columns.difference(["seed"])
    grouped = cost.groupby(KEY, dropna=False)
    summary = grouped[list(numeric)].mean().reset_index()
    text_columns = [c for c in ("branch_kind", "encoding", "entanglement", "observables", "simulator") if c in cost]
    if text_columns:
        summary = summary.merge(grouped[text_columns].first().reset_index(), on=KEY, how="left")
    summary["runs"] = grouped.size().to_numpy()
    return summary


def _circuit_ablation(cost: pd.DataFrame, evaluation: pd.DataFrame, training: pd.DataFrame) -> pd.DataFrame:
    quantum = cost[cost["branch_kind"].astype(str) == "vqqn"]
    if quantum.empty:
        return pd.DataFrame()
    columns = ["qubits", "circuit_layers", "encoding", "entanglement", "observables"]
    config_cols = ["run_id"] + KEY + columns + ["circuit_depth", "cnot_gate_count", "quantum_circuit_parameters", "train_seconds"]
    configs = quantum[[c for c in config_cols if c in quantum]]
    final = evaluation[evaluation["evaluation_condition"] == "final"] if not evaluation.empty else pd.DataFrame()
    success = final.groupby("run_id")["success"].mean().rename("final_success") if not final.empty else None
    diagnostics = (
        training.groupby("run_id")
        .agg(
            mean_core_gradient_norm=("branch_core_gradient_norm", "mean"),
            core_gradient_variance=("branch_core_gradient_norm", "var"),
            saturation_rate=("branch_saturation_rate", "mean"),
        )
        if not training.empty and "branch_core_gradient_norm" in training
        else None
    )
    merged = configs.set_index("run_id")
    if success is not None:
        merged = merged.join(success)
    if diagnostics is not None:
        merged = merged.join(diagnostics)
    merged = merged.reset_index()
    group_cols = KEY + [c for c in columns if c in merged]
    aggregations = {c: "mean" for c in merged.columns if c not in group_cols + ["run_id"] and pd.api.types.is_numeric_dtype(merged[c])}
    result = merged.groupby(group_cols, dropna=False).agg(aggregations).reset_index()
    result["runs"] = merged.groupby(group_cols, dropna=False).size().to_numpy()
    return result


def _training_dynamics(training: pd.DataFrame) -> pd.DataFrame:
    aggregations = {
        "td_loss": "mean",
        "mean_q_value": "mean",
        "max_q_value": "max",
        "std_q_value": "mean",
        "gradient_norm": "mean",
        "target_network_difference": "mean",
        "mean_is_weight": "mean",
    }
    available = {k: v for k, v in aggregations.items() if k in training}
    result = training.groupby(["run_id"] + KEY + ["seed"], dropna=False).agg(available).reset_index()
    if "gate_mean" in training:
        gate = training.dropna(subset=["gate_mean"]).sort_values("gradient_update")
        if not gate.empty:
            summary = gate.groupby("run_id").agg(
                gate_mean_first=("gate_mean", "first"),
                gate_mean_last=("gate_mean", "last"),
            )
            result = result.merge(summary.reset_index(), on="run_id", how="left")
    return result


def _quantum_diagnostics(training: pd.DataFrame) -> pd.DataFrame:
    if "branch_core_gradient_norm" not in training:
        return pd.DataFrame()
    subset = training.dropna(subset=["branch_core_gradient_norm"])
    if subset.empty:
        return pd.DataFrame()
    return (
        subset.groupby(["run_id"] + KEY + ["seed"], dropna=False)
        .agg(
            mean_core_gradient_norm=("branch_core_gradient_norm", "mean"),
            median_core_gradient_norm=("branch_core_gradient_norm", "median"),
            std_core_gradient_norm=("branch_core_gradient_norm", "std"),
            min_core_gradient_norm=("branch_core_gradient_norm", "min"),
            max_core_gradient_norm=("branch_core_gradient_norm", "max"),
            mean_feature_value=("branch_mean_feature_value", "mean"),
            std_feature_value=("branch_std_feature_value", "mean"),
            saturation_rate=("branch_saturation_rate", "mean"),
        )
        .reset_index()
    )


def _complexity(episodes: pd.DataFrame, evaluation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    tasks = set(episodes["task_id"]) if not episodes.empty else set()
    if not evaluation.empty:
        tasks |= set(evaluation["task_id"])
    for task_id in sorted(tasks):
        task_episodes = episodes[episodes["task_id"] == task_id] if not episodes.empty else pd.DataFrame()
        random_final = evaluation[
            (evaluation["task_id"] == task_id)
            & (evaluation["base_method"] == "random")
            & (evaluation["evaluation_condition"] == "final")
        ] if not evaluation.empty else pd.DataFrame()
        rows.append(
            {
                "task_id": task_id,
                "avg_action_candidates": task_episodes["mean_candidates"].mean() if not task_episodes.empty else float("nan"),
                "max_action_candidates": task_episodes["max_candidates"].max() if not task_episodes.empty else float("nan"),
                "avg_training_episode_steps": task_episodes["steps"].mean() if not task_episodes.empty else float("nan"),
                "avg_eval_candidates_per_episode": (
                    evaluation[evaluation["task_id"] == task_id]["candidates_scored"].mean() if not evaluation.empty else float("nan")
                ),
                "random_success": random_final["success"].mean() if not random_final.empty else float("nan"),
            }
        )
    return pd.DataFrame(rows)
