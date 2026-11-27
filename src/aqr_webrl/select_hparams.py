"""Select each method's hyperparameters from a finished tuning suite.

Every base method is given the same grid (comparable search opportunity, plan section 4)
and selection uses only development seeds and validation instances; the chosen settings
are written to a YAML file that final configs reference via ``hparams_file``. Final
runs then use fresh training seeds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from aqr_webrl.analysis.tables import load_suite


def select(suite_root: Path, metric: str) -> tuple[dict, pd.DataFrame]:
    data = load_suite(suite_root)
    evaluation, runs = data["evaluation"], data["runs"]
    if evaluation.empty:
        raise SystemExit(f"No evaluation rows under {suite_root}")
    if metric == "auc":
        subset = evaluation[evaluation["evaluation_condition"] == "checkpoint"]
    else:
        subset = evaluation[evaluation["evaluation_condition"] == "final"]
    per_task = subset.groupby(["method", "base_method", "task_id", "seed"])["success"].mean().reset_index()
    scores = per_task.groupby(["method", "base_method"])["success"].agg(["mean", "std", "count"]).reset_index()
    overrides = runs.drop_duplicates("method").set_index("method")["overrides"]
    scores["overrides"] = scores["method"].map(overrides)
    scores = scores.sort_values(["base_method", "mean", "method"], ascending=[True, False, True])
    chosen: dict[str, dict] = {}
    for base, group in scores.groupby("base_method"):
        if base == "random":
            continue
        best = group.iloc[0]
        chosen[base] = json.loads(best["overrides"]) if isinstance(best["overrides"], str) else {}
    scores["selected"] = scores.groupby("base_method").cumcount() == 0
    return chosen, scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root", type=Path, required=True)
    parser.add_argument("--metric", choices=("auc", "final"), default="auc")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    chosen, scores = select(args.suite_root, args.metric)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        yaml.safe_dump(
            {"selected_from": str(args.suite_root), "metric": args.metric, "methods": chosen},
            file,
            sort_keys=True,
        )
    report = args.output.with_suffix(".report.csv")
    scores.to_csv(report, index=False)
    print(scores.to_string(index=False))
    print(f"\nSelected hyperparameters -> {args.output}\nFull ranking -> {report}")


if __name__ == "__main__":
    main()
