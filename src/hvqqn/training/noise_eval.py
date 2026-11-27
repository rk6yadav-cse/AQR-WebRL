from __future__ import annotations

import argparse
from pathlib import Path

import torch

from hvqqn.tasks import DEFAULT_MAX_STEPS
from hvqqn.training.evaluate import evaluate_checkpoint


NOISE_CONDITIONS = {
    "ideal": {"vqqn_noise": 0.0, "vqqn_shots": None},
    "low": {"vqqn_noise": 0.001, "vqqn_shots": 1024},
    "moderate": {"vqqn_noise": 0.003, "vqqn_shots": 1024},
    "high": {"vqqn_noise": 0.005, "vqqn_shots": 1024},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a frozen VQQN under noise.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--render-mode", choices=("headless", "human"), default="headless")
    parser.add_argument("--output-dir", type=Path, default=Path("results/noise"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--eval-seed", type=int, default=200000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint["method"] not in {
        "vqqn_dqn",
        "vqqn",
        "gnn_vqqn_dqn",
        "residual_vqqn_dqn",
        "residual_vqqn",
    }:
        raise ValueError("Noise evaluation expects a VQQN checkpoint.")
    max_steps = args.max_steps or DEFAULT_MAX_STEPS.get(checkpoint["task_id"], 10)
    for name, overrides in NOISE_CONDITIONS.items():
        result = evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            episodes=args.episodes,
            max_steps=max_steps,
            render_mode=args.render_mode,
            output_dir=args.output_dir,
            device=torch.device(args.device),
            eval_seed=args.eval_seed,
            model_overrides=overrides,
            label=f"noise_{name}",
        )
        print(name, result)


if __name__ == "__main__":
    main()
