from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from hvqqn.config import ModelConfig
from hvqqn.env.candidate_actions import CandidateAction, generate_candidates
from hvqqn.env.encoding import encode_state
from hvqqn.env.miniwob_factory import make_miniwob_env
from hvqqn.models.networks import build_q_network
from hvqqn.tasks import DEFAULT_MAX_STEPS
from hvqqn.training.rule_based import choose_action


def rank_checkpoint(
    *,
    checkpoint_path: Path,
    episodes: int,
    max_steps: int | None,
    render_mode: str,
    eval_seed: int,
    device: torch.device,
    output_path: Path | None = None,
) -> dict[str, float]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    task_id = checkpoint["task_id"]
    method = checkpoint["method"]
    config = ModelConfig(**dict(checkpoint["model_config"]))
    policy = build_q_network(method, config).to(device)
    policy.load_state_dict(checkpoint["state_dict"])
    policy.eval()
    max_steps = max_steps or DEFAULT_MAX_STEPS.get(task_id, 10)

    rows = []
    env = make_miniwob_env(task_id, render_mode=render_mode)
    try:
        for episode in range(episodes):
            observation, info = env.reset(seed=eval_seed + episode)
            for step in range(1, max_steps + 1):
                reference_action, _ = choose_action(observation)
                candidates = generate_candidates(observation)
                reference_index = _find_action_index(candidates, reference_action)
                if reference_action is None or reference_index is None or not candidates:
                    break
                with torch.no_grad():
                    encoded = encode_state(observation, candidates, device=device)
                    q_values = policy(encoded).detach().cpu()
                reference_q = q_values[reference_index]
                rank = int((q_values > reference_q).sum().item()) + 1
                rows.append(
                    {
                        "episode": episode,
                        "step": step,
                        "rank": rank,
                        "candidate_count": len(candidates),
                        "top1": rank == 1,
                        "reciprocal_rank": 1.0 / rank,
                        "reference_action": reference_action.to_record(),
                    }
                )
                observation, reward, terminated, truncated, info = env.step(
                    reference_action.to_env_action(env)
                )
                if terminated or truncated:
                    break
    finally:
        env.close()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row) + "\n")

    if not rows:
        return {
            "states": 0.0,
            "top1_accuracy": 0.0,
            "mrr": 0.0,
            "mean_rank": 0.0,
            "mean_candidate_count": 0.0,
        }
    return {
        "states": float(len(rows)),
        "top1_accuracy": mean(1.0 if row["top1"] else 0.0 for row in rows),
        "mrr": mean(float(row["reciprocal_rank"]) for row in rows),
        "mean_rank": mean(float(row["rank"]) for row in rows),
        "mean_candidate_count": mean(float(row["candidate_count"]) for row in rows),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank rule-based reference actions with a trained checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--render-mode", choices=("headless", "human"), default="headless")
    parser.add_argument("--eval-seed", type=int, default=400000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = rank_checkpoint(
        checkpoint_path=args.checkpoint,
        episodes=args.episodes,
        max_steps=args.max_steps,
        render_mode=args.render_mode,
        eval_seed=args.eval_seed,
        device=torch.device(args.device),
        output_path=args.output,
    )
    print(summary)


def _find_action_index(
    candidates: list[CandidateAction], action: CandidateAction | None
) -> int | None:
    if action is None:
        return None
    key = _action_key(action)
    for idx, candidate in enumerate(candidates):
        if _action_key(candidate) == key:
            return idx
    return None


def _action_key(action: CandidateAction) -> tuple[str, int, int | None]:
    return (action.action_type.value, action.ref, action.field_index)


if __name__ == "__main__":
    main()
