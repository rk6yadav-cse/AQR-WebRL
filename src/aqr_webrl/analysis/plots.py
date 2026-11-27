"""Paper figures generated from the same raw run files as the tables."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


METHOD_ORDER = (
    "random", "mlp_dqn", "gnn_dqn", "gnn_matched_dqn", "fourier_dqn", "vqqn_dqn",
    "residual_vqqn_dqn", "residual_fourier_dqn", "aqr_dqn", "aqr_classical_dqn",
    "aqr_random_gate_dqn", "aqr_shortlist_dqn",
)


def method_color(method: str):
    """Stable, distinct colour per method across every figure (tab20 palette)."""
    base = method.split("@", 1)[0]
    index = METHOD_ORDER.index(base) if base in METHOD_ORDER else len(METHOD_ORDER) + hash(method) % 8
    return plt.get_cmap("tab20")(index % 20)


def build_figures(suite_root: Path, data: dict[str, pd.DataFrame]) -> list[Path]:
    figures = Path(suite_root) / "figures"
    figures.mkdir(exist_ok=True)
    outputs: list[Path] = []
    evaluation = data.get("evaluation", pd.DataFrame())
    if evaluation.empty:
        return outputs
    outputs += _learning_curves(evaluation, figures)
    outputs += _final_success(evaluation, figures)
    outputs += _gate_tradeoff(evaluation, figures)
    outputs += _condition_bars(evaluation, figures, "noise", "noise_robustness.png")
    outputs += _condition_bars(evaluation, figures, "perturbation", "generalization_perturbations.png")
    return outputs


def _learning_curves(evaluation: pd.DataFrame, figures: Path) -> list[Path]:
    checkpoints = evaluation[evaluation["evaluation_condition"] == "checkpoint"]
    if checkpoints.empty:
        return []
    per_seed = (
        checkpoints.groupby(["task_id", "method", "seed", "checkpoint_step"])["success"].mean().reset_index()
    )
    tasks = sorted(per_seed["task_id"].unique())
    columns = min(3, len(tasks))
    rows = int(np.ceil(len(tasks) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 3.6 * rows), squeeze=False)
    for ax, task in zip(axes.flat, tasks):
        for method, group in per_seed[per_seed["task_id"] == task].groupby("method"):
            curve = group.groupby("checkpoint_step")["success"].agg(["mean", "sem"]).reset_index()
            ax.plot(curve["checkpoint_step"], curve["mean"], label=method, color=method_color(method))
            ax.fill_between(
                curve["checkpoint_step"],
                curve["mean"] - 1.96 * curve["sem"].fillna(0),
                curve["mean"] + 1.96 * curve["sem"].fillna(0),
                alpha=0.15,
                color=method_color(method),
            )
        ax.set_title(task.replace("miniwob/", ""))
        ax.set_xlabel("training interactions")
        ax.set_ylabel("validation success")
        ax.set_ylim(-0.02, 1.02)
    for ax in list(axes.flat)[len(tasks):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    fig.tight_layout()
    path = figures / "learning_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return [path]


def _final_success(evaluation: pd.DataFrame, figures: Path) -> list[Path]:
    final = evaluation[evaluation["evaluation_condition"] == "final"]
    if final.empty:
        return []
    per_seed = final.groupby(["task_id", "method", "seed"])["success"].mean().reset_index()
    summary = per_seed.groupby(["task_id", "method"])["success"].agg(["mean", "sem"]).reset_index()
    tasks = sorted(summary["task_id"].unique())
    methods = sorted(summary["method"].unique())
    width = 0.8 / max(1, len(methods))
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(tasks)), 4))
    for offset, method in enumerate(methods):
        part = summary[summary["method"] == method].set_index("task_id").reindex(tasks)
        positions = np.arange(len(tasks)) + offset * width
        ax.bar(positions, part["mean"], width, yerr=1.96 * part["sem"].fillna(0), label=method, capsize=2, color=method_color(method))
    ax.set_xticks(np.arange(len(tasks)) + 0.4 - width / 2)
    ax.set_xticklabels([t.replace("miniwob/", "") for t in tasks], rotation=20, ha="right")
    ax.set_ylabel("final test success")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    path = figures / "final_success_by_task.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return [path]


def _gate_tradeoff(evaluation: pd.DataFrame, figures: Path) -> list[Path]:
    subset = evaluation[evaluation["evaluation_condition"] == "gate_budget"]
    if subset.empty:
        return []
    grouped = (
        subset.groupby(["method", "condition_value"])
        .agg(success=("success", "mean"), calls=("branch_calls", "sum"), scored=("candidates_scored", "sum"))
        .reset_index()
    )
    grouped["usage"] = grouped["calls"] / grouped["scored"].clip(lower=1)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for method, group in grouped.groupby("method"):
        group = group.sort_values("usage")
        ax.plot(group["usage"] * 100, group["success"], marker="o", label=method, color=method_color(method))
    ax.set_xlabel("measured branch usage (% of candidates)")
    ax.set_ylabel("test success")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = figures / "gate_tradeoff.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return [path]


def _condition_bars(evaluation: pd.DataFrame, figures: Path, condition: str, name: str) -> list[Path]:
    subset = evaluation[evaluation["evaluation_condition"] == condition]
    if subset.empty:
        return []
    summary = subset.groupby(["method", "condition_value"])["success"].mean().unstack("condition_value")
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(summary.columns) * len(summary)), 3.6))
    summary.plot.bar(ax=ax)
    ax.set_ylabel("test success")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, title=condition)
    fig.tight_layout()
    path = figures / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return [path]
