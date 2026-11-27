from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import torch

from hvqqn.agents.dqn_agent import DQNAgent
from hvqqn.config import ModelConfig
from hvqqn.env.candidate_actions import observation_signature
from hvqqn.env.miniwob_factory import make_miniwob_env
from hvqqn.models.networks import build_q_network
from hvqqn.results.dom_metrics import dom_state_hash, state_revisit_ratio
from hvqqn.results.writer import PaperResultWriter
from hvqqn.tasks import DEFAULT_MAX_STEPS, task_slug
from hvqqn.utils.io import append_jsonl
from hvqqn.utils.seeds import seed_everything


@dataclass(frozen=True)
class EvaluationResult:
    task_id: str
    method: str
    seed: int
    episodes: int
    success_rate: float
    mean_steps: float
    log_path: str


def evaluate_checkpoint(
    *,
    checkpoint_path: Path,
    episodes: int,
    max_steps: int,
    render_mode: str,
    output_dir: Path,
    device: torch.device,
    eval_seed: int,
    model_overrides: dict | None = None,
    label: str = "eval",
    paper_writer: PaperResultWriter | None = None,
    run_id: str | None = None,
    config_name: str = "",
) -> EvaluationResult:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    task_id = checkpoint["task_id"]
    method = checkpoint["method"]
    seed = int(checkpoint["seed"])
    model_config_raw = dict(checkpoint["model_config"])
    if model_overrides:
        model_config_raw.update(model_overrides)
    model_config = ModelConfig(**model_config_raw)
    policy = build_q_network(method, model_config).to(device)
    policy.load_state_dict(checkpoint["state_dict"])
    policy.eval()
    agent = DQNAgent(
        policy,
        gamma=1.0,
        learning_rate=1e-6,
        batch_size=1,
        learning_starts=10**9,
        grad_clip_norm=0.0,
        device=device,
    )
    rng = random.Random(eval_seed)
    seed_everything(eval_seed)
    log_path = output_dir / method / f"{task_slug(task_id)}_seed{seed}_{label}.jsonl"
    if log_path.exists():
        log_path.unlink()

    rewards: list[float] = []
    steps_list: list[int] = []
    env = make_miniwob_env(task_id, render_mode=render_mode)
    try:
        for episode in range(episodes):
            observation, info = env.reset(seed=eval_seed + episode)
            state_hashes = [dom_state_hash(observation)]
            reward_value = 0.0
            steps = 0
            no_ops = 0
            inference_latencies = []
            for step in range(1, max_steps + 1):
                before_signature = observation_signature(observation)
                started = time.perf_counter()
                action, candidates = agent.select_action(
                    observation,
                    epsilon=0.0,
                    rng=rng,
                )
                inference_latencies.append((time.perf_counter() - started) * 1000.0)
                if action is None:
                    break
                observation, reward, terminated, truncated, info = env.step(
                    action.to_env_action(env)
                )
                after_signature = observation_signature(observation)
                state_hashes.append(dom_state_hash(observation))
                reward_value = float(reward)
                steps = step
                if not (terminated or truncated) and before_signature == after_signature:
                    no_ops += 1
                if terminated or truncated:
                    break
            rewards.append(reward_value)
            steps_list.append(steps)
            censored_steps = steps if reward_value > 0.0 else max_steps + 1
            unique_states = len(set(state_hashes))
            revisit_ratio = state_revisit_ratio(state_hashes)
            no_op_rate = no_ops / steps if steps else 0.0
            latency = mean(inference_latencies) if inference_latencies else 0.0
            append_jsonl(
                log_path,
                {
                    "task_id": task_id,
                    "method": method,
                    "train_seed": seed,
                    "eval_seed": eval_seed,
                    "label": label,
                    "episode": episode,
                    "reward": reward_value,
                    "success": reward_value > 0.0,
                    "steps": steps,
                    "censored_steps": censored_steps,
                    "unique_dom_states": unique_states,
                    "state_revisit_ratio": revisit_ratio,
                    "no_op_rate": no_op_rate,
                    "valid_action_rate": 1.0,
                    "inference_latency_ms": latency,
                    "model_overrides": model_overrides or {},
                },
            )
            if paper_writer and run_id:
                paper_writer.write_evaluation(
                    {
                        "run_id": run_id,
                        "config_name": config_name,
                        "task_id": task_id,
                        "algorithm": method,
                        "seed": seed,
                        "evaluation_condition": label,
                        "checkpoint_step": checkpoint.get("interactions", 0),
                        "evaluation_episode": episode,
                        "success": reward_value > 0.0,
                        "reward": reward_value,
                        "steps": steps,
                        "censored_steps": censored_steps,
                        "unique_dom_states": unique_states,
                        "state_revisit_ratio": revisit_ratio,
                        "no_op_rate": no_op_rate,
                        "valid_action_rate": 1.0,
                        "inference_latency_ms": latency,
                    }
                )
    finally:
        env.close()

    return EvaluationResult(
        task_id=task_id,
        method=method,
        seed=seed,
        episodes=episodes,
        success_rate=mean(1.0 if reward > 0 else 0.0 for reward in rewards),
        mean_steps=mean(steps_list) if steps_list else 0.0,
        log_path=str(log_path),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained DQN checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--render-mode", choices=("headless", "human"), default="headless")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-seed", type=int, default=100000)
    parser.add_argument("--vqqn-noise", type=float, default=None)
    parser.add_argument("--vqqn-shots", type=int, default=None)
    parser.add_argument("--label", default="eval")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    max_steps = args.max_steps or DEFAULT_MAX_STEPS.get(checkpoint["task_id"], 10)
    result = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        episodes=args.episodes,
        max_steps=max_steps,
        render_mode=args.render_mode,
        output_dir=args.output_dir,
        device=torch.device(args.device),
        eval_seed=args.eval_seed,
        model_overrides={
            key: value
            for key, value in {
                "vqqn_noise": args.vqqn_noise,
                "vqqn_shots": args.vqqn_shots,
            }.items()
            if value is not None
        },
        label=args.label,
    )
    print(result)


if __name__ == "__main__":
    main()
