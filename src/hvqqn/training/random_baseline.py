from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

from hvqqn.env.candidate_actions import (
    generate_candidates,
    observation_signature,
)
from hvqqn.env.miniwob_factory import make_miniwob_env
from hvqqn.results.dom_metrics import dom_state_hash, state_revisit_ratio
from hvqqn.results.writer import PaperResultWriter


DEVELOPMENT_TASKS = (
    "miniwob/click-button-v1",
    "miniwob/click-checkboxes-v1",
    "miniwob/enter-text-v1",
    "miniwob/choose-list-v1",
)

DEFAULT_MAX_STEPS = {
    "miniwob/click-button-v1": 8,
    "miniwob/click-checkboxes-v1": 10,
    "miniwob/enter-text-v1": 12,
    "miniwob/choose-list-v1": 10,
    "miniwob/click-option-v1": 10,
    "miniwob/use-autocomplete-nodelay-v1": 12,
    "miniwob/click-menu-2-v1": 20,
    "miniwob/form-sequence-v1": 20,
}


@dataclass(frozen=True)
class EpisodeResult:
    task_id: str
    episode: int
    seed: int
    success: bool
    final_reward: float
    steps: int
    mean_candidates: float
    max_candidates: int
    no_op_rate: float
    no_op_action_count: int
    valid_action_count: int
    invalid_action_count: int
    unique_dom_states: int
    state_revisit_ratio: float
    mean_inference_latency_ms: float
    empty_candidate_set: bool


def run_episode(
    env,
    task_id: str,
    *,
    episode: int,
    seed: int,
    max_steps: int,
    rng: random.Random,
) -> EpisodeResult:
    observation, info = env.reset(seed=seed)
    candidate_counts: list[int] = []
    no_ops = 0
    state_hashes = [dom_state_hash(observation)]
    inference_latencies: list[float] = []
    steps = 0
    final_reward = 0.0
    empty_candidate_set = False

    for step in range(1, max_steps + 1):
        candidates = generate_candidates(observation)
        candidate_counts.append(len(candidates))
        if not candidates:
            empty_candidate_set = True
            break

        before_signature = observation_signature(observation)
        started = time.perf_counter()
        candidate = rng.choice(candidates)
        inference_latencies.append((time.perf_counter() - started) * 1000.0)
        action = candidate.to_env_action(env)
        observation, reward, terminated, truncated, info = env.step(action)
        after_signature = observation_signature(observation)
        state_hashes.append(dom_state_hash(observation))

        steps = step
        final_reward = float(reward)
        if not terminated and before_signature == after_signature:
            no_ops += 1
        if terminated or truncated:
            break

    return EpisodeResult(
        task_id=task_id,
        episode=episode,
        seed=seed,
        success=final_reward > 0.0,
        final_reward=final_reward,
        steps=steps,
        mean_candidates=mean(candidate_counts) if candidate_counts else 0.0,
        max_candidates=max(candidate_counts) if candidate_counts else 0,
        no_op_rate=(no_ops / steps) if steps else 0.0,
        no_op_action_count=no_ops,
        valid_action_count=steps,
        invalid_action_count=0,
        unique_dom_states=len(set(state_hashes)),
        state_revisit_ratio=state_revisit_ratio(state_hashes),
        mean_inference_latency_ms=mean(inference_latencies)
        if inference_latencies
        else 0.0,
        empty_candidate_set=empty_candidate_set,
    )


def run_task(
    task_id: str,
    *,
    episodes: int,
    base_seed: int,
    max_steps: int,
    render_mode: str,
    output_path: Path | None,
    paper_writer: PaperResultWriter | None = None,
    run_id: str | None = None,
    config_name: str = "",
    seed_label: int | None = None,
    evaluation_condition: str = "eval",
) -> list[EpisodeResult]:
    rng = random.Random(base_seed)
    results: list[EpisodeResult] = []
    canonical_seed = base_seed if seed_label is None else seed_label
    env = make_miniwob_env(task_id, render_mode=render_mode)
    try:
        for episode in range(episodes):
            seed = base_seed + episode
            result = run_episode(
                env,
                task_id,
                episode=episode,
                seed=seed,
                max_steps=max_steps,
                rng=rng,
            )
            results.append(result)
            if output_path:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                with output_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(asdict(result)) + "\n")
            if paper_writer and run_id:
                censored_steps = result.steps if result.success else max_steps + 1
                paper_writer.write_episode(
                    {
                        "run_id": run_id,
                        "config_name": config_name,
                        "task_id": task_id,
                        "algorithm": "random",
                        "seed": canonical_seed,
                        "episode_id": episode,
                        "training_interactions": 0,
                        "episode_reward": result.final_reward,
                        "terminal_reward": result.final_reward,
                        "success": result.success,
                        "episode_steps": result.steps,
                        "censored_steps_to_success": censored_steps,
                        "wall_clock_seconds": 0.0,
                        "unique_dom_states": result.unique_dom_states,
                        "state_revisit_ratio": result.state_revisit_ratio,
                        "valid_action_count": result.valid_action_count,
                        "invalid_action_count": result.invalid_action_count,
                        "no_op_action_count": result.no_op_action_count,
                        "mean_candidate_actions": result.mean_candidates,
                        "max_candidate_actions": result.max_candidates,
                    }
                )
                paper_writer.write_evaluation(
                    {
                        "run_id": run_id,
                        "config_name": config_name,
                        "task_id": task_id,
                        "algorithm": "random",
                        "seed": canonical_seed,
                        "evaluation_condition": evaluation_condition,
                        "checkpoint_step": 0,
                        "evaluation_episode": episode,
                        "success": result.success,
                        "reward": result.final_reward,
                        "steps": result.steps,
                        "censored_steps": censored_steps,
                        "unique_dom_states": result.unique_dom_states,
                        "state_revisit_ratio": result.state_revisit_ratio,
                        "no_op_rate": result.no_op_rate,
                        "valid_action_rate": 1.0,
                        "inference_latency_ms": result.mean_inference_latency_ms,
                    }
                )
    finally:
        env.close()
    return results


def summarize(results: list[EpisodeResult]) -> dict[str, float]:
    return {
        "episodes": float(len(results)),
        "success_rate": mean(1.0 if result.success else 0.0 for result in results),
        "avg_steps": mean(result.steps for result in results),
        "avg_candidates": mean(result.mean_candidates for result in results),
        "avg_no_op_rate": mean(result.no_op_rate for result in results),
        "empty_candidate_episodes": sum(
            1.0 if result.empty_candidate_set else 0.0 for result in results
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the random MiniWoB baseline.")
    parser.add_argument("--tasks", nargs="+", default=list(DEVELOPMENT_TASKS))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--render-mode",
        choices=("headless", "human"),
        default="headless",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/random_baseline.jsonl"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output and args.output.exists():
        args.output.unlink()

    for task_id in args.tasks:
        max_steps = args.max_steps or DEFAULT_MAX_STEPS.get(task_id, 10)
        results = run_task(
            task_id,
            episodes=args.episodes,
            base_seed=args.seed,
            max_steps=max_steps,
            render_mode=args.render_mode,
            output_path=args.output,
        )
        summary = summarize(results)
        print(
            f"{task_id}: "
            f"success={summary['success_rate']:.2f}, "
            f"avg_steps={summary['avg_steps']:.2f}, "
            f"avg_candidates={summary['avg_candidates']:.2f}, "
            f"no_op={summary['avg_no_op_rate']:.2f}, "
            f"empty={summary['empty_candidate_episodes']:.0f}"
        )


if __name__ == "__main__":
    main()
