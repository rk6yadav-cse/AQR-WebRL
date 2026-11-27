from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def aggregate_jsonl(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        if path.exists() and path.stat().st_size:
            frame = pd.read_json(path, lines=True)
            frame["source"] = str(path)
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    data = pd.concat(frames, ignore_index=True)
    group_cols = [col for col in ["task_id", "method", "seed", "train_seed"] if col in data]
    if not group_cols:
        return data
    aggregations = {}
    if "success" in data:
        aggregations["success"] = "mean"
    if "reward" in data:
        aggregations["reward"] = "mean"
    if "steps" in data:
        aggregations["steps"] = "mean"
    if "loss" in data:
        aggregations["loss"] = "mean"
    return data.groupby(group_cols, dropna=False).agg(aggregations).reset_index()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate HVQQN JSONL result files.")
    parser.add_argument("--inputs", nargs="+", type=Path, default=list(Path("results").rglob("*.jsonl")))
    parser.add_argument("--output", type=Path, default=Path("results/summary.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = aggregate_jsonl(args.inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    print(f"Wrote {args.output} with {len(summary)} rows")


if __name__ == "__main__":
    main()
