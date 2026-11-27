from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_learning_curves(input_paths: list[Path], output: Path) -> None:
    frames = [pd.read_json(path, lines=True) for path in input_paths if path.exists()]
    if not frames:
        raise ValueError("No input records found.")
    data = pd.concat(frames, ignore_index=True)
    data = data.sort_values("interactions")
    fig, ax = plt.subplots(figsize=(8, 5))
    for (task_id, method, seed), group in data.groupby(["task_id", "method", "seed"]):
        rolling = group["success"].astype(float).rolling(20, min_periods=1).mean()
        label = f"{task_id} {method} seed={seed}"
        ax.plot(group["interactions"], rolling, label=label, alpha=0.8)
    ax.set_xlabel("Browser interactions")
    ax.set_ylabel("Rolling success rate")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=7)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot HVQQN learning curves.")
    parser.add_argument("--inputs", nargs="+", type=Path, default=list(Path("results").rglob("*_train.jsonl")))
    parser.add_argument("--output", type=Path, default=Path("results/learning_curves.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_learning_curves(args.inputs, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
