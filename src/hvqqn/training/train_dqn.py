from __future__ import annotations

import argparse
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import torch

from hvqqn.agents.dqn_agent import DQNAgent
from hvqqn.agents.epsilon_schedule import LinearEpsilonSchedule
from hvqqn.agents.replay_buffer import ReplayBuffer, Transition
from hvqqn.config import DQNConfig, ModelConfig
from hvqqn.env.candidate_actions import CandidateAction, generate_candidates, observation_signature
from hvqqn.env.grounding import action_alignment_score
from hvqqn.env.miniwob_factory import make_miniwob_env
from hvqqn.models.networks import (
    build_q_network,
    count_parameters,
    find_vqqn_head,
    model_config_to_dict,
    model_cost_breakdown,
)
from hvqqn.results.dom_metrics import dom_state_hash, state_revisit_ratio
from hvqqn.results.writer import PaperResultWriter
from hvqqn.tasks import DEFAULT_MAX_STEPS, task_slug
from hvqqn.utils.io import append_jsonl, ensure_parent
from hvqqn.utils.metrics import safe_mean
from hvqqn.utils.seeds import seed_everything


@dataclass(frozen=True)
class TrainingResult:
    task_id: str
    method: str
    seed: int
    episodes: int
    interactions: int
    success_rate: float
    checkpoint_path: str
    log_path: str


@dataclass(frozen=True)
class _EpisodeStep:
    observation: dict[str, Any]
    action: CandidateAction
    learning_reward: float
    next_observation: dict[str, Any]
    done: bool


def train_task(
    *,
    task_id: str,
    method: str,
    seed: int,
    train_interactions: int,
    max_steps: int,
    render_mode: str,
    dqn_config: DQNConfig,
    model_config: ModelConfig,
    output_dir: Path,
    checkpoint_dir: Path,
    device: torch.device,
    paper_writer: PaperResultWriter | None = None,
    run_id: str | None = None,
    config_name: str = "",
    eval_interval: int = 0,
    checkpoint_eval_episodes: int = 0,
    eval_seed_base: int = 100000,
    checkpoint_interval: int = 0,
    resume_from: Path | None = None,
) -> TrainingResult:
    seed_everything(seed)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    rng = random.Random(seed)
    log_path = output_dir / method / f"{task_slug(task_id)}_seed{seed}_train.jsonl"
    checkpoint_path = (
        checkpoint_dir / method / f"{task_slug(task_id)}_seed{seed}.pt"
    )
    recovery_path = (
        checkpoint_dir / method / f"{task_slug(task_id)}_seed{seed}_latest.pt"
    )
    resume_path = Path(resume_from) if resume_from else None
    should_resume = bool(resume_path and resume_path.exists())
    if log_path.exists() and not should_resume:
        log_path.unlink()

    policy = build_q_network(method, model_config)
    agent = DQNAgent(
        policy,
        gamma=dqn_config.gamma,
        learning_rate=dqn_config.learning_rate,
        encoder_learning_rate=dqn_config.encoder_learning_rate,
        quantum_learning_rate=dqn_config.quantum_learning_rate,
        batch_size=dqn_config.batch_size,
        learning_starts=dqn_config.learning_starts,
        grad_clip_norm=dqn_config.grad_clip_norm,
        success_replay_fraction=dqn_config.success_replay_fraction,
        priority_alpha=dqn_config.priority_alpha,
        device=device,
    )
    replay = ReplayBuffer(dqn_config.replay_capacity)
    epsilon = LinearEpsilonSchedule(
        dqn_config.epsilon_start,
        dqn_config.epsilon_end,
        int(train_interactions * dqn_config.epsilon_decay_fraction),
    )

    episode = 0
    interactions = 0
    rewards: list[float] = []
    started = time.perf_counter()
    next_eval_at = eval_interval if eval_interval > 0 else None
    effective_checkpoint_interval = checkpoint_interval or eval_interval
    next_checkpoint_at = (
        effective_checkpoint_interval if effective_checkpoint_interval > 0 else None
    )
    if should_resume and resume_path is not None:
        state = _load_recovery_checkpoint(
            resume_path=resume_path,
            task_id=task_id,
            method=method,
            seed=seed,
            agent=agent,
            device=device,
        )
        replay = state["replay"]
        interactions = int(state["interactions"])
        episode = int(state["episode"])
        rewards = [float(value) for value in state.get("rewards", [])]
        next_eval_at = state.get("next_eval_at")
        next_checkpoint_at = state.get("next_checkpoint_at")
        if next_eval_at is None and eval_interval > 0:
            next_eval_at = _next_interval_after(interactions, eval_interval)
        if next_checkpoint_at is None and effective_checkpoint_interval > 0:
            next_checkpoint_at = _next_interval_after(
                interactions,
                effective_checkpoint_interval,
            )
        if state.get("rng_state") is not None:
            rng.setstate(state["rng_state"])
        if state.get("torch_rng_state") is not None:
            torch.set_rng_state(state["torch_rng_state"])
        if (
            device.type == "cuda"
            and torch.cuda.is_available()
            and state.get("cuda_rng_state_all") is not None
        ):
            torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])

    env = make_miniwob_env(task_id, render_mode=render_mode)
    try:
        while interactions < train_interactions:
            observation, info = env.reset(seed=seed + episode)
            episode_reward = 0.0
            episode_losses: list[float] = []
            candidate_counts: list[int] = []
            state_hashes = [dom_state_hash(observation)]
            no_ops = 0
            done = False
            steps = 0
            episode_steps: list[_EpisodeStep] = []
            shaped_reward_sum = 0.0

            for step in range(1, max_steps + 1):
                eps = epsilon.value(interactions)
                action, candidates = agent.select_action(
                    observation,
                    epsilon=eps,
                    rng=rng,
                )
                candidate_counts.append(len(candidates))
                if action is None:
                    break

                before_signature = observation_signature(observation)
                potential_before = _state_potential(observation) if dqn_config.reward_shaping_lambda > 0.0 else 0.0
                next_observation, reward, terminated, truncated, info = env.step(
                    action.to_env_action(env)
                )
                potential_after = _state_potential(next_observation) if dqn_config.reward_shaping_lambda > 0.0 else 0.0
                after_signature = observation_signature(next_observation)
                state_hashes.append(dom_state_hash(next_observation))
                done = bool(terminated or truncated)
                episode_reward = float(reward)
                learning_reward = float(reward)
                if dqn_config.reward_shaping_lambda > 0.0:
                    learning_reward += dqn_config.reward_shaping_lambda * (
                        dqn_config.gamma * potential_after - potential_before
                    )
                shaped_reward_sum += learning_reward
                steps = step
                episode_steps.append(
                    _EpisodeStep(
                        observation=observation,
                        action=action,
                        learning_reward=learning_reward,
                        next_observation=next_observation,
                        done=done,
                    )
                )
                train_every = max(1, int(dqn_config.train_every))
                should_optimize = (interactions + 1) % train_every == 0
                if should_optimize:
                    for _ in range(max(1, int(dqn_config.gradient_steps_per_train))):
                        optimization = agent.optimize(replay, rng)
                        if optimization is None:
                            continue
                        episode_losses.append(float(optimization["td_loss"]))
                        if paper_writer and run_id:
                            paper_writer.write_training(
                                {
                                    "run_id": run_id,
                                    "config_name": config_name,
                                    "task_id": task_id,
                                    "algorithm": method,
                                    "seed": seed,
                                    "env_step": interactions,
                                    "gradient_update": int(
                                        optimization["gradient_update"]
                                    ),
                                    "epsilon": eps,
                                    "td_loss": optimization["td_loss"],
                                    "mean_abs_td_error": optimization[
                                        "mean_abs_td_error"
                                    ],
                                    "mean_q_value": optimization["mean_q_value"],
                                    "max_q_value": optimization["max_q_value"],
                                    "std_q_value": optimization["std_q_value"],
                                    "gradient_norm": optimization["gradient_norm"],
                                    "target_network_difference": optimization[
                                        "target_network_difference"
                                    ],
                                    "replay_buffer_size": len(replay),
                                    "learning_rate": dqn_config.learning_rate,
                                    "wall_clock_seconds": time.perf_counter() - started,
                                }
                            )
                            _write_quantum_metrics_if_available(
                                paper_writer=paper_writer,
                                run_id=run_id,
                                config_name=config_name,
                                task_id=task_id,
                                method=method,
                                seed=seed,
                                gradient_update=int(optimization["gradient_update"]),
                                model=agent.policy,
                            )
                interactions += 1
                if interactions % dqn_config.target_update_interval == 0:
                    agent.update_target()
                if not done and before_signature == after_signature:
                    no_ops += 1
                observation = next_observation
                if done or interactions >= train_interactions:
                    break

            _add_episode_to_replay(
                replay,
                episode_steps,
                gamma=dqn_config.gamma,
                n_step=max(1, int(dqn_config.n_step)),
                success=episode_reward > 0.0,
            )
            rewards.append(episode_reward)
            censored_steps = steps if episode_reward > 0.0 else max_steps + 1
            append_jsonl(
                log_path,
                {
                    "task_id": task_id,
                    "method": method,
                    "seed": seed,
                    "episode": episode,
                    "interactions": interactions,
                    "reward": episode_reward,
                    "learning_reward": shaped_reward_sum,
                    "success": episode_reward > 0.0,
                    "steps": steps,
                    "epsilon": epsilon.value(interactions),
                    "loss": safe_mean(episode_losses),
                    "mean_candidates": safe_mean([float(x) for x in candidate_counts]),
                    "no_op_rate": no_ops / steps if steps else 0.0,
                    "done": done,
                    "elapsed_sec": time.perf_counter() - started,
                },
            )
            if paper_writer and run_id:
                paper_writer.write_episode(
                    {
                        "run_id": run_id,
                        "config_name": config_name,
                        "task_id": task_id,
                        "algorithm": method,
                        "seed": seed,
                        "episode_id": episode,
                        "training_interactions": interactions,
                        "episode_reward": episode_reward,
                        "terminal_reward": episode_reward,
                        "success": episode_reward > 0.0,
                        "episode_steps": steps,
                        "censored_steps_to_success": censored_steps,
                        "wall_clock_seconds": time.perf_counter() - started,
                        "unique_dom_states": len(set(state_hashes)),
                        "state_revisit_ratio": state_revisit_ratio(state_hashes),
                        "valid_action_count": steps,
                        "invalid_action_count": 0,
                        "no_op_action_count": no_ops,
                        "mean_candidate_actions": safe_mean(
                            [float(x) for x in candidate_counts]
                        ),
                        "max_candidate_actions": max(candidate_counts)
                        if candidate_counts
                        else 0,
                    }
                )
                while (
                    next_eval_at is not None
                    and checkpoint_eval_episodes > 0
                    and interactions >= next_eval_at
                ):
                    _write_periodic_evaluation(
                        paper_writer=paper_writer,
                        run_id=run_id,
                        config_name=config_name,
                        task_id=task_id,
                        method=method,
                        seed=seed,
                        agent=agent,
                        episodes=checkpoint_eval_episodes,
                        max_steps=max_steps,
                        render_mode=render_mode,
                        checkpoint_step=next_eval_at,
                        eval_seed=eval_seed_base + seed * 1000 + next_eval_at,
                    )
                    next_eval_at += eval_interval
            episode += 1
            while (
                next_checkpoint_at is not None
                and effective_checkpoint_interval > 0
                and interactions >= next_checkpoint_at
            ):
                _save_recovery_checkpoint(
                    path=recovery_path,
                    task_id=task_id,
                    method=method,
                    seed=seed,
                    interactions=interactions,
                    episode=episode,
                    rewards=rewards,
                    agent=agent,
                    replay=replay,
                    rng=rng,
                    model_config=model_config,
                    dqn_config=dqn_config,
                    next_eval_at=next_eval_at,
                    next_checkpoint_at=next_checkpoint_at
                    + effective_checkpoint_interval,
                    interrupted=False,
                )
                next_checkpoint_at += effective_checkpoint_interval
    except BaseException:
        if interactions > 0:
            _save_recovery_checkpoint(
                path=recovery_path,
                task_id=task_id,
                method=method,
                seed=seed,
                interactions=interactions,
                episode=episode,
                rewards=rewards,
                agent=agent,
                replay=replay,
                rng=rng,
                model_config=model_config,
                dqn_config=dqn_config,
                next_eval_at=next_eval_at,
                next_checkpoint_at=next_checkpoint_at,
                interrupted=True,
            )
        raise
    finally:
        env.close()

    ensure_parent(checkpoint_path)
    torch.save(
        {
            "task_id": task_id,
            "method": method,
            "seed": seed,
            "interactions": interactions,
            "model_config": model_config_to_dict(model_config),
            "dqn_config": asdict(dqn_config),
            "state_dict": agent.policy.state_dict(),
            "parameters": count_parameters(agent.policy),
        },
        checkpoint_path,
    )
    if paper_writer and run_id:
        cost = model_cost_breakdown(agent.policy)
        paper_writer.write_model_cost(
            {
                "run_id": run_id,
                "config_name": config_name,
                "task_id": task_id,
                "algorithm": method,
                "seed": seed,
                **cost,
                "training_time_seconds": time.perf_counter() - started,
                "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device)
                if device.type == "cuda" and torch.cuda.is_available()
                else 0,
            }
        )
    return TrainingResult(
        task_id=task_id,
        method=method,
        seed=seed,
        episodes=episode,
        interactions=interactions,
        success_rate=mean(1.0 if reward > 0.0 else 0.0 for reward in rewards),
        checkpoint_path=str(checkpoint_path),
        log_path=str(log_path),
    )


def _save_recovery_checkpoint(
    *,
    path: Path,
    task_id: str,
    method: str,
    seed: int,
    interactions: int,
    episode: int,
    rewards: list[float],
    agent: DQNAgent,
    replay: ReplayBuffer,
    rng: random.Random,
    model_config: ModelConfig,
    dqn_config: DQNConfig,
    next_eval_at: int | None,
    next_checkpoint_at: int | None,
    interrupted: bool,
) -> None:
    ensure_parent(path)
    torch.save(
        {
            "checkpoint_type": "hvqqn_training_recovery",
            "checkpoint_version": 1,
            "task_id": task_id,
            "method": method,
            "seed": seed,
            "interactions": interactions,
            "episode": episode,
            "rewards": rewards,
            "model_config": model_config_to_dict(model_config),
            "dqn_config": asdict(dqn_config),
            "state_dict": agent.policy.state_dict(),
            "target_state_dict": agent.target.state_dict(),
            "optimizer_state_dict": agent.optimizer.state_dict(),
            "gradient_updates": agent.gradient_updates,
            "replay": replay,
            "rng_state": rng.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None,
            "next_eval_at": next_eval_at,
            "next_checkpoint_at": next_checkpoint_at,
            "interrupted": interrupted,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        path,
    )


def _load_recovery_checkpoint(
    *,
    resume_path: Path,
    task_id: str,
    method: str,
    seed: int,
    agent: DQNAgent,
    device: torch.device,
) -> dict[str, Any]:
    state = torch.load(resume_path, map_location="cpu", weights_only=False)
    if state.get("task_id") != task_id:
        raise ValueError(f"Recovery checkpoint task mismatch: {resume_path}")
    if state.get("method") != method:
        raise ValueError(f"Recovery checkpoint method mismatch: {resume_path}")
    if int(state.get("seed", -1)) != int(seed):
        raise ValueError(f"Recovery checkpoint seed mismatch: {resume_path}")

    agent.policy.load_state_dict(state["state_dict"])
    agent.target.load_state_dict(state.get("target_state_dict", state["state_dict"]))
    optimizer_state = state.get("optimizer_state_dict")
    if optimizer_state:
        agent.optimizer.load_state_dict(optimizer_state)
    agent.gradient_updates = int(state.get("gradient_updates", 0))
    return state


def _next_interval_after(current: int, interval: int) -> int | None:
    if interval <= 0:
        return None
    return ((int(current) // int(interval)) + 1) * int(interval)


def _add_episode_to_replay(
    replay: ReplayBuffer,
    steps: list[_EpisodeStep],
    *,
    gamma: float,
    n_step: int,
    success: bool,
) -> None:
    for start in range(len(steps)):
        reward = 0.0
        bootstrap_discount = 1.0
        done = False
        last = start
        for offset in range(n_step):
            idx = start + offset
            if idx >= len(steps):
                break
            last = idx
            reward += bootstrap_discount * steps[idx].learning_reward
            done = steps[idx].done
            bootstrap_discount *= gamma
            if done:
                break
        replay.add(
            Transition(
                observation=steps[start].observation,
                action=steps[start].action,
                reward=reward,
                next_observation=steps[last].next_observation,
                done=done,
                bootstrap_discount=bootstrap_discount,
                n_steps=last - start + 1,
                success_trajectory=success,
            )
        )


def _state_potential(observation: dict[str, Any]) -> float:
    candidates = generate_candidates(observation)
    if not candidates:
        return 0.0
    elements = {
        _ref_int(element.get("ref", 0)): element
        for element in observation.get("dom_elements", ())
        if _ref_int(element.get("ref", 0)) > 0
    }
    return max(
        action_alignment_score(observation, candidate, elements.get(candidate.ref))
        for candidate in candidates
    )


def _ref_int(value: Any) -> int:
    if value is None:
        return 0
    if hasattr(value, "item"):
        return int(value.item())
    if isinstance(value, (list, tuple)) and value:
        return _ref_int(value[0])
    return int(value)


def _write_periodic_evaluation(
    *,
    paper_writer: PaperResultWriter,
    run_id: str,
    config_name: str,
    task_id: str,
    method: str,
    seed: int,
    agent: DQNAgent,
    episodes: int,
    max_steps: int,
    render_mode: str,
    checkpoint_step: int,
    eval_seed: int,
) -> None:
    rng = random.Random(eval_seed)
    was_training = agent.policy.training
    agent.policy.eval()
    env = make_miniwob_env(task_id, render_mode=render_mode)
    try:
        for episode in range(episodes):
            observation, info = env.reset(seed=eval_seed + episode)
            state_hashes = [dom_state_hash(observation)]
            reward_value = 0.0
            steps = 0
            no_ops = 0
            inference_latencies: list[float] = []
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
            paper_writer.write_evaluation(
                {
                    "run_id": run_id,
                    "config_name": config_name,
                    "task_id": task_id,
                    "algorithm": method,
                    "seed": seed,
                    "evaluation_condition": "eval_checkpoint",
                    "checkpoint_step": checkpoint_step,
                    "evaluation_episode": episode,
                    "success": reward_value > 0.0,
                    "reward": reward_value,
                    "steps": steps,
                    "censored_steps": steps if reward_value > 0.0 else max_steps + 1,
                    "unique_dom_states": len(set(state_hashes)),
                    "state_revisit_ratio": state_revisit_ratio(state_hashes),
                    "no_op_rate": no_ops / steps if steps else 0.0,
                    "valid_action_rate": 1.0,
                    "inference_latency_ms": mean(inference_latencies)
                    if inference_latencies
                    else 0.0,
                }
            )
    finally:
        env.close()
        if was_training:
            agent.policy.train()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DQN MiniWoB agent.")
    parser.add_argument(
        "--method",
        choices=(
            "mlp_dqn",
            "gnn_dqn",
            "gnn_matched_dqn",
            "vqqn_dqn",
            "residual_vqqn_dqn",
        ),
        required=True,
    )
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-interactions", type=int, default=10000)
    parser.add_argument("--eval-interval", type=int, default=0)
    parser.add_argument("--checkpoint-eval-episodes", type=int, default=0)
    parser.add_argument("--checkpoint-interval", type=int, default=0)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--eval-seed-base", type=int, default=100000)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--render-mode", choices=("headless", "human"), default="headless")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-starts", type=int, default=1000)
    parser.add_argument("--train-every", type=int, default=1)
    parser.add_argument("--gradient-steps-per-train", type=int, default=1)
    parser.add_argument("--n-step", type=int, default=1)
    parser.add_argument("--success-replay-fraction", type=float, default=0.0)
    parser.add_argument("--priority-alpha", type=float, default=0.0)
    parser.add_argument("--reward-shaping-lambda", type=float, default=0.0)
    parser.add_argument("--encoder-learning-rate", type=float, default=None)
    parser.add_argument("--quantum-learning-rate", type=float, default=None)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--matched-hidden-dim", type=int, default=8)
    parser.add_argument("--gnn-dim", type=int, default=96)
    parser.add_argument("--gnn-layers", type=int, default=2)
    parser.add_argument("--vqqn-qubits", type=int, default=4)
    parser.add_argument("--vqqn-layers", type=int, default=2)
    parser.add_argument("--no-vqqn-entanglement", action="store_true")
    parser.add_argument("--no-vqqn-data-reuploading", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dqn_config = DQNConfig(
        batch_size=args.batch_size,
        learning_starts=args.learning_starts,
        train_every=args.train_every,
        gradient_steps_per_train=args.gradient_steps_per_train,
        n_step=args.n_step,
        success_replay_fraction=args.success_replay_fraction,
        priority_alpha=args.priority_alpha,
        reward_shaping_lambda=args.reward_shaping_lambda,
        encoder_learning_rate=args.encoder_learning_rate,
        quantum_learning_rate=args.quantum_learning_rate,
    )
    model_config = ModelConfig(
        hidden_dim=args.hidden_dim,
        matched_hidden_dim=args.matched_hidden_dim,
        gnn_dim=args.gnn_dim,
        gnn_layers=args.gnn_layers,
        vqqn_qubits=args.vqqn_qubits,
        vqqn_layers=args.vqqn_layers,
        vqqn_entanglement=not args.no_vqqn_entanglement,
        vqqn_data_reuploading=not args.no_vqqn_data_reuploading,
    )
    result = train_task(
        task_id=args.task,
        method=args.method,
        seed=args.seed,
        train_interactions=args.train_interactions,
        max_steps=args.max_steps or DEFAULT_MAX_STEPS.get(args.task, 10),
        render_mode=args.render_mode,
        dqn_config=dqn_config,
        model_config=model_config,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        device=torch.device(args.device),
        eval_interval=args.eval_interval,
        checkpoint_eval_episodes=args.checkpoint_eval_episodes,
        eval_seed_base=args.eval_seed_base,
        checkpoint_interval=args.checkpoint_interval,
        resume_from=args.resume_from,
    )
    print(result)


def _write_quantum_metrics_if_available(
    *,
    paper_writer: PaperResultWriter,
    run_id: str,
    config_name: str,
    task_id: str,
    method: str,
    seed: int,
    gradient_update: int,
    model: torch.nn.Module,
) -> None:
    head = find_vqqn_head(model)
    if head is None:
        return
    snapshot = head.quantum_metric_snapshot()
    paper_writer.write_quantum(
        {
            "run_id": run_id,
            "config_name": config_name,
            "task_id": task_id,
            "algorithm": method,
            "seed": seed,
            "gradient_update": gradient_update,
            **snapshot,
        }
    )


if __name__ == "__main__":
    main()
