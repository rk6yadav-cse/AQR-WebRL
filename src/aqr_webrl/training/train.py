"""Train one (method, seed, task-set) run and evaluate it under the frozen protocol.

A run moves through ``status`` values stored in ``run.json``:
``training`` -> ``trained`` (final checkpoint saved) -> ``complete`` (all evaluations done).
Interrupted training resumes from the recovery checkpoint; an interrupted evaluation
phase is redone from the final checkpoint.
"""
from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch

from hvqqn.env.candidate_actions import generate_candidates, observation_signature
from hvqqn.env.grounding import action_alignment_score
from hvqqn.results.dom_metrics import dom_state_hash, state_revisit_ratio
from hvqqn.utils.seeds import seed_everything
from aqr_webrl.agents.dqn import DQNLearner
from aqr_webrl.agents.replay import PrioritizedReplay, n_step_transitions
from aqr_webrl.config import ExperimentConfig, ResolvedMethod, resolved_to_dict
from aqr_webrl.env.encoding import collate, encode_observation
from aqr_webrl.env.pool import EnvPool
from aqr_webrl.models.adaptive_gate import calibrated_threshold
from aqr_webrl.models.factory import (
    ADAPTIVE_METHODS,
    KNOWN_METHODS,
    build_model,
    circuit_spec,
    parameter_breakdown,
)
from aqr_webrl.models.networks import AdaptiveResidualQNetwork, QNetwork
from aqr_webrl.quantum.noise import NoiseModel
from aqr_webrl.results.writer import RunWriter
from aqr_webrl.tasks import max_steps_for, train_instance_seed
from aqr_webrl.training.evaluate import EvalRequest, branch_calls, run_evaluation

CHECKPOINT_FORMAT = "aqr-webrl-2"
ALL_STAGES = frozenset({"final", "gate_budget", "noise", "perturbation", "shortlist_recall"})
TRAIN_PHASES = ("train", "act", "target")


@dataclass(frozen=True)
class RunContext:
    run_id: str
    suite_id: str
    config_name: str
    config: ExperimentConfig
    method: ResolvedMethod
    seed: int
    train_tasks: tuple[str, ...]
    heldout_tasks: tuple[str, ...]
    run_dir: Path
    checkpoint_path: Path
    recovery_path: Path
    device: torch.device
    simulator_device: str

    def base_row(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "suite_id": self.suite_id,
            "config_name": self.config_name,
            "method": self.method.name,
            "base_method": self.method.base_method,
            "seed": self.seed,
        }

    @property
    def task_label(self) -> str:
        return self.train_tasks[0] if len(self.train_tasks) == 1 else "multitask"


def execute_run(ctx: RunContext) -> dict[str, Any]:
    """Train (or resume) and evaluate one run; returns the final run metadata."""
    writer = RunWriter(ctx.run_dir)
    meta = writer.read_meta()
    if meta.get("status") == "complete":
        return meta
    meta.update(
        {
            "run_id": ctx.run_id,
            "suite_id": ctx.suite_id,
            "config_name": ctx.config_name,
            "method": resolved_to_dict(ctx.method),
            "seed": ctx.seed,
            "train_tasks": list(ctx.train_tasks),
            "heldout_tasks": list(ctx.heldout_tasks),
            "checkpoint_path": str(ctx.checkpoint_path),
            "device": str(ctx.device),
            "simulator_device": ctx.simulator_device,
        }
    )
    meta.setdefault("started_at", time.strftime("%Y-%m-%d %H:%M:%S"))
    with EnvPool(ctx.config.render_mode) as pool:
        if ctx.method.base_method == "random":
            meta["status"] = "trained"
            writer.write_meta(meta)
            _filter_final_rows(writer)
            meta["final_evaluation"] = _final_evaluations(ctx, writer, pool, model=None, calibration=None)
        else:
            if meta.get("status") != "trained" or not ctx.checkpoint_path.exists():
                meta["status"] = "training"
                writer.write_meta(meta)
                training = _train(ctx, writer, pool)
                meta.update(training)
                meta["status"] = "trained"
                writer.write_meta(meta)
            else:
                _filter_final_rows(writer)
            model, calibration = load_trained_model(ctx.checkpoint_path, ctx.device, ctx.simulator_device)
            eval_started = time.perf_counter()
            meta["final_evaluation"] = _final_evaluations(ctx, writer, pool, model=model, calibration=calibration)
            meta["eval_seconds"] = meta.get("eval_seconds", 0.0) + (time.perf_counter() - eval_started)
            _write_cost_row(ctx, writer, model, meta)
    meta["status"] = "complete"
    meta["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    writer.write_meta(meta)
    if not ctx.config.keep_recovery_checkpoint and ctx.recovery_path.exists():
        ctx.recovery_path.unlink()
    return meta


def _train(ctx: RunContext, writer: RunWriter, pool: EnvPool) -> dict[str, Any]:
    config, method = ctx.config, ctx.method
    dqn = method.dqn
    seed_everything(ctx.seed)
    rng = random.Random(ctx.seed)
    np_rng = np.random.default_rng(ctx.seed)
    if ctx.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(ctx.device)
    model = build_model(method, simulator_device=ctx.simulator_device)
    learner = DQNLearner(
        model,
        dqn=dqn,
        gate=method.gate,
        device=ctx.device,
        total_interactions=config.train_interactions,
    )
    replay = PrioritizedReplay(dqn.replay_capacity, success_priority_boost=dqn.success_priority_boost)
    state = {
        "interactions": 0,
        "episode": 0,
        "train_seconds": 0.0,
        "eval_seconds": 0.0,
        "next_eval_at": config.eval_interval if config.eval_interval > 0 else None,
        "next_recovery_at": config.recovery_interval if config.recovery_interval > 0 else None,
        "online_successes": 0,
    }
    if ctx.recovery_path.exists():
        state = _load_recovery(ctx, learner, replay, rng, np_rng)
        writer.truncate_after(state["interactions"])
    decay_steps = max(1, int(config.train_interactions * dqn.epsilon_decay_fraction))

    def epsilon(step: int) -> float:
        ratio = min(1.0, step / decay_steps)
        return dqn.epsilon_start + ratio * (dqn.epsilon_end - dqn.epsilon_start)

    segment_started = time.perf_counter()
    while state["interactions"] < config.train_interactions:
        task_id = ctx.train_tasks[state["episode"] % len(ctx.train_tasks)]
        max_steps = max_steps_for(task_id, config.max_steps)
        env = pool.get(task_id)
        observation, _ = env.reset(seed=train_instance_seed(ctx.seed, state["episode"]))
        hashes = [dom_state_hash(observation)]
        steps: list[tuple] = []
        candidate_counts: list[int] = []
        episode_reward = 0.0
        shaped_total = 0.0
        no_ops = 0
        calls_before = branch_calls(learner.model, ("act",))
        candidates = generate_candidates(observation)
        encoded = encode_observation(observation, candidates) if candidates else None
        for _ in range(max_steps):
            if encoded is None:
                break
            candidate_counts.append(len(candidates))
            eps = epsilon(state["interactions"])
            action_index = learner.act(encoded, eps, rng)
            before_signature = observation_signature(observation)
            potential_before = _potential(observation, candidates) if dqn.reward_shaping_lambda else 0.0
            next_observation, reward, terminated, truncated, _ = env.step(
                candidates[action_index].to_env_action(env)
            )
            done = bool(terminated or truncated)
            hashes.append(dom_state_hash(next_observation))
            next_candidates = [] if done else generate_candidates(next_observation)
            next_encoded = encode_observation(next_observation, next_candidates) if next_candidates else None
            learning_reward = float(reward)
            if dqn.reward_shaping_lambda:
                # Potential-based shaping with Phi(terminal) = 0 keeps the optimal policy unchanged.
                potential_after = 0.0 if done else _potential(next_observation, next_candidates)
                learning_reward += dqn.reward_shaping_lambda * (dqn.gamma * potential_after - potential_before)
            shaped_total += learning_reward
            episode_reward = float(reward)
            steps.append((encoded, action_index, learning_reward, done))
            if not done and before_signature == observation_signature(next_observation):
                no_ops += 1
            state["interactions"] += 1
            if state["interactions"] % dqn.train_every == 0 and len(replay) >= max(dqn.learning_starts, dqn.batch_size):
                for _ in range(dqn.gradient_steps_per_train):
                    log_now = (learner.gradient_updates + 1) % max(1, config.log_interval) == 0
                    metrics = learner.update(replay, np_rng, state["interactions"], diagnostics=log_now)
                    if log_now:
                        writer.write(
                            "training",
                            {
                                **ctx.base_row(),
                                **metrics,
                                "interactions": state["interactions"],
                                "epsilon": eps,
                                "target_network_difference": learner.target_difference(),
                                "replay_size": len(replay),
                                "success_transitions": replay.success_count(),
                                "train_seconds": state["train_seconds"] + time.perf_counter() - segment_started,
                            },
                        )
            if state["interactions"] % dqn.target_update_interval == 0:
                learner.sync_target()
            observation, candidates, encoded = next_observation, next_candidates, next_encoded
            if done or state["interactions"] >= config.train_interactions:
                break
        # Horizon/budget truncation is not termination: bootstrap from the next state.
        final_next_state = encoded if steps and not steps[-1][3] else None
        if not steps:
            state["empty_episodes"] = state.get("empty_episodes", 0) + 1
            if state["empty_episodes"] > 50:
                raise RuntimeError(f"{task_id}: 50 consecutive episodes without candidate actions")
        else:
            state["empty_episodes"] = 0
        success = episode_reward > 0.0
        state["online_successes"] += int(success)
        for transition in n_step_transitions(
            steps,
            final_next_state,
            gamma=dqn.gamma,
            n_step=max(1, dqn.n_step),
            success=success,
            task_id=task_id,
        ):
            replay.add(transition)
        step_count = len(steps)
        writer.write(
            "episodes",
            {
                **ctx.base_row(),
                "task_id": task_id,
                "episode": state["episode"],
                "interactions": state["interactions"],
                "reward": episode_reward,
                "learning_reward": shaped_total,
                "success": success,
                "steps": step_count,
                "censored_steps": step_count if success else max_steps + 1,
                "epsilon": epsilon(state["interactions"]),
                "mean_candidates": mean(candidate_counts) if candidate_counts else 0.0,
                "max_candidates": max(candidate_counts) if candidate_counts else 0,
                "no_op_rate": no_ops / step_count if step_count else 0.0,
                "unique_dom_states": len(set(hashes)),
                "state_revisit_ratio": state_revisit_ratio(hashes),
                "branch_calls": branch_calls(learner.model, ("act",)) - calls_before,
                "train_seconds": state["train_seconds"] + time.perf_counter() - segment_started,
            },
        )
        state["episode"] += 1
        if state["next_eval_at"] is not None and state["interactions"] >= state["next_eval_at"]:
            state["train_seconds"] += time.perf_counter() - segment_started
            eval_started = time.perf_counter()
            while state["next_eval_at"] is not None and state["interactions"] >= state["next_eval_at"]:
                _checkpoint_evaluation(ctx, writer, pool, learner, replay, state)
                state["next_eval_at"] += config.eval_interval
            state["eval_seconds"] += time.perf_counter() - eval_started
            segment_started = time.perf_counter()
        if state["next_recovery_at"] is not None and state["interactions"] >= state["next_recovery_at"]:
            state["train_seconds"] += time.perf_counter() - segment_started
            while state["interactions"] >= state["next_recovery_at"]:
                state["next_recovery_at"] += config.recovery_interval
            _save_recovery(ctx, learner, replay, rng, np_rng, state)
            segment_started = time.perf_counter()
    state["train_seconds"] += time.perf_counter() - segment_started
    _save_final_checkpoint(ctx, learner, replay, state)
    return {
        "interactions": state["interactions"],
        "episodes": state["episode"],
        "train_seconds": state["train_seconds"],
        "eval_seconds": state["eval_seconds"],
        "gradient_updates": learner.gradient_updates,
        "online_success_rate": state["online_successes"] / max(1, state["episode"]),
        "train_branch_calls": {
            phase: branch_calls(learner.model, (phase,)) + branch_calls(learner.target, (phase,))
            for phase in TRAIN_PHASES
        },
        "peak_cuda_memory_bytes": (
            torch.cuda.max_memory_allocated(ctx.device) if ctx.device.type == "cuda" else 0
        ),
    }


def _potential(observation: dict[str, Any], candidates) -> float:
    if not candidates:
        return 0.0
    elements = {}
    for element in observation.get("dom_elements", ()):
        ref = element.get("ref")
        ref = int(ref.item()) if hasattr(ref, "item") else int(ref or 0)
        if ref > 0:
            elements[ref] = element
    return max(action_alignment_score(observation, c, elements.get(c.ref)) for c in candidates)


def _eval_tasks(ctx: RunContext) -> list[tuple[str, str]]:
    return [(task, "train") for task in ctx.train_tasks] + [(task, "heldout") for task in ctx.heldout_tasks]


def _checkpoint_evaluation(ctx, writer, pool, learner, replay, state) -> None:
    config = ctx.config
    model = learner.model
    samples = gate_calibration_samples(model, replay, ctx.device, ctx.method.gate.calibration_states)
    threshold = _set_threshold(model, samples, ctx.method.gate.budget, ctx.method.gate.threshold)
    cumulative = {
        "cumulative_train_seconds": state["train_seconds"],
        "cumulative_gradient_updates": learner.gradient_updates,
        "cumulative_branch_calls": sum(
            branch_calls(net, TRAIN_PHASES) for net in (learner.model, learner.target)
        ),
        "gate_threshold": threshold,
    }
    for task_id, split in _eval_tasks(ctx):
        request = EvalRequest(
            task_id=task_id,
            task_split=split,
            episodes=config.checkpoint_eval_episodes,
            seed_base=config.validation_seed_base,
            max_steps=max_steps_for(task_id, config.max_steps),
            condition="checkpoint",
            checkpoint_step=state["next_eval_at"],
        )
        rows, _ = run_evaluation(
            request,
            pool=pool,
            model=model,
            device=ctx.device,
            base_row=ctx.base_row(),
            rng_seed=ctx.seed,
            extra_row=cumulative,
        )
        writer.write_many("evaluation", rows)
    model.train()


def _set_threshold(model: QNetwork | None, samples, budget: float | None, default: float) -> float | str:
    if not isinstance(model, AdaptiveResidualQNetwork) or model.gate is None:
        return ""
    model.eval_threshold = calibrated_threshold(samples, budget, default)
    return model.eval_threshold


def gate_calibration_samples(model: QNetwork, replay: PrioritizedReplay, device, states: int) -> torch.Tensor | None:
    """Current-model gate values on the most recent training states.

    The hard-gate threshold for a quantum-use budget b is the (1 - b) quantile of these
    values, so it is calibrated on training-distribution states under the *final* gate
    (gate values drift during training) and never on test episodes.
    """
    if not isinstance(model, AdaptiveResidualQNetwork) or model.gate is None or len(replay) == 0:
        return None
    recent = replay.recent_states(states)
    if not recent:
        return None
    values = []
    for start in range(0, len(recent), 256):
        values.append(model.gate_values(collate(recent[start : start + 256], device)).cpu())
    return torch.cat(values)


def _final_evaluations(ctx, writer, pool, *, model, calibration, stages=ALL_STAGES) -> dict[str, Any]:
    """Final test evaluation plus the pre-registered secondary evaluations."""
    config = ctx.config
    summaries: dict[str, Any] = {}
    base = ctx.base_row()
    is_adaptive = isinstance(model, AdaptiveResidualQNetwork)
    has_quantum = model is not None and model.branch is not None and model.branch.is_quantum
    default_threshold = ""
    if is_adaptive and model.gate is not None:
        model.eval_threshold = calibrated_threshold(calibration, ctx.method.gate.budget, ctx.method.gate.threshold)
        default_threshold = model.eval_threshold
    final_episodes = (
        config.random_eval_episodes or config.eval_episodes
        if ctx.method.base_method == "random"
        else config.eval_episodes
    )

    def evaluate(task_id, split, condition, value, episodes, perturbation="none", threshold=default_threshold):
        request = EvalRequest(
            task_id=task_id,
            task_split=split,
            episodes=episodes,
            seed_base=config.test_seed_base,
            max_steps=max_steps_for(task_id, config.max_steps),
            condition=condition,
            condition_value=str(value),
            perturbation=perturbation,
            checkpoint_step=config.train_interactions,
        )
        rows, summary = run_evaluation(
            request,
            pool=pool,
            model=model,
            device=ctx.device,
            base_row=base,
            rng_seed=ctx.seed + 7919,
            extra_row={"gate_threshold": threshold},
        )
        writer.write_many("evaluation", rows)
        summaries[f"{condition}:{value}:{task_id}"] = summary
        return summary

    for task_id, split in _eval_tasks(ctx):
        if "final" in stages:
            evaluate(task_id, split, "final", "", final_episodes)
        if "gate_budget" in stages and is_adaptive and config.gate_budget_eval:
            for budget in config.gate_budget_eval:
                if model.gate is not None:
                    model.eval_threshold = calibrated_threshold(calibration, float(budget), ctx.method.gate.threshold)
                    evaluate(task_id, split, "gate_budget", budget, config.gate_eval_episodes, threshold=model.eval_threshold)
                else:
                    original_rate = model.gate_config.random_rate
                    model.gate_config = _with_rate(model.gate_config, float(budget))
                    evaluate(task_id, split, "gate_budget", budget, config.gate_eval_episodes, threshold="")
                    model.gate_config = _with_rate(model.gate_config, original_rate)
            if model.gate is not None:
                model.eval_threshold = default_threshold
        if "noise" in stages and has_quantum and config.noise_eval:
            for name in config.noise_eval:
                condition = config.noise_conditions[name]
                model.branch.set_backend(
                    NoiseModel(condition.one_qubit_error, condition.two_qubit_error, condition.readout_error),
                    condition.shots,
                    seed=ctx.seed,
                )
                evaluate(task_id, split, "noise", name, config.noise_eval_episodes)
            model.branch.set_backend(None, None)
        for perturbation in config.perturbation_eval if "perturbation" in stages else ():
            if perturbation == "none":
                continue
            evaluate(task_id, split, "perturbation", perturbation, config.perturbation_eval_episodes, perturbation=perturbation)
        if "shortlist_recall" in stages and config.shortlist_recall_eval and is_adaptive and model.gate_config.shortlist_k > 0:
            evaluate(task_id, split, "shortlist_recall", "", config.gate_eval_episodes)
    return summaries


def _with_rate(gate_config, rate: float):
    from dataclasses import replace

    return replace(gate_config, random_rate=rate)


def _filter_final_rows(writer: RunWriter) -> None:
    """Drop partial post-training rows before redoing the evaluation phase."""
    from aqr_webrl.results.writer import _filter_csv

    _filter_csv(writer.paths["evaluation"], lambda row: row.get("evaluation_condition") == "checkpoint")
    _filter_csv(writer.paths["cost"], lambda row: False)


def _write_cost_row(ctx: RunContext, writer: RunWriter, model: QNetwork, meta: dict[str, Any]) -> None:
    breakdown = parameter_breakdown(model)
    kind = KNOWN_METHODS[ctx.method.base_method]["branch"] or ""
    spec = circuit_spec(ctx.method)
    resources = spec.resources() if kind else {}
    calls = meta.get("train_branch_calls", {}) or {}
    train_calls = sum(int(calls.get(phase, 0)) for phase in TRAIN_PHASES)
    writer.write(
        "cost",
        {
            **ctx.base_row(),
            "task_id": ctx.task_label,
            **breakdown,
            **({k: v for k, v in resources.items() if k != "circuit_parameters"} if kind == "vqqn" else {}),
            "encoding": spec.encoding if kind == "vqqn" else "",
            "entanglement": spec.entanglement if kind == "vqqn" else "",
            "observables": spec.observables if kind == "vqqn" else "",
            "branch_kind": kind,
            "train_branch_calls": calls.get("train", 0),
            "act_branch_calls": calls.get("act", 0),
            "target_branch_calls": calls.get("target", 0),
            "eval_branch_calls": model.branch.calls.get("eval", 0) if model.branch is not None else 0,
            "projected_qpu_shots_training": train_calls * ctx.config.shots_per_circuit_call if kind == "vqqn" else 0,
            "train_seconds": meta.get("train_seconds", 0.0),
            "eval_seconds": meta.get("eval_seconds", 0.0),
            "gradient_updates": meta.get("gradient_updates", 0),
            "interactions": meta.get("interactions", 0),
            "episodes": meta.get("episodes", 0),
            "peak_cuda_memory_bytes": meta.get("peak_cuda_memory_bytes", 0),
            "simulator": f"torch-statevector@{ctx.simulator_device}" if kind == "vqqn" else "",
        },
    )


def _save_final_checkpoint(ctx: RunContext, learner: DQNLearner, replay: PrioritizedReplay, state) -> None:
    ctx.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "method": resolved_to_dict(ctx.method),
            "seed": ctx.seed,
            "train_tasks": list(ctx.train_tasks),
            "interactions": state["interactions"],
            "state_dict": learner.model.state_dict(),
            "gate_calibration": gate_calibration_samples(
                learner.model, replay, ctx.device, ctx.method.gate.calibration_states
            ),
            "parameters": parameter_breakdown(learner.model),
            "config_path": ctx.config.source_path,
        },
        ctx.checkpoint_path,
    )


def load_trained_model(path: Path, device: torch.device, simulator_device: str = "cpu"):
    from aqr_webrl.config import resolved_from_dict

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not an AQR-WebRL 2.0 checkpoint")
    method = resolved_from_dict(checkpoint["method"])
    model = build_model(method, simulator_device=simulator_device)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    if isinstance(model, AdaptiveResidualQNetwork):
        model.gate_warmup = False
    return model, checkpoint.get("gate_calibration")


def _save_recovery(ctx, learner, replay, rng, np_rng, state) -> None:
    ctx.recovery_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = ctx.recovery_path.with_suffix(".tmp")
    torch.save(
        {
            "format": CHECKPOINT_FORMAT + "-recovery",
            "run_id": ctx.run_id,
            "model": learner.model.state_dict(),
            "target": learner.target.state_dict(),
            "optimizer": learner.optimizer.state_dict(),
            "gradient_updates": learner.gradient_updates,
            "branch_calls": {
                "model": dict(learner.model.branch.calls) if learner.model.branch is not None else {},
                "target": dict(learner.target.branch.calls) if learner.target.branch is not None else {},
            },
            "replay": replay,
            "rng": rng.getstate(),
            "np_rng": np_rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "state": dict(state),
        },
        temporary,
    )
    temporary.replace(ctx.recovery_path)


def _load_recovery(ctx, learner, replay, rng, np_rng) -> dict[str, Any]:
    saved = torch.load(ctx.recovery_path, map_location="cpu", weights_only=False)
    if saved.get("run_id") != ctx.run_id:
        raise ValueError(f"Recovery checkpoint {ctx.recovery_path} belongs to another run")
    learner.model.load_state_dict(saved["model"])
    learner.target.load_state_dict(saved["target"])
    learner.optimizer.load_state_dict(saved["optimizer"])
    learner.gradient_updates = int(saved["gradient_updates"])
    learner._sync_warmup()
    for network, key in ((learner.model, "model"), (learner.target, "target")):
        if network.branch is not None:
            network.branch.calls.clear()
            network.branch.calls.update(saved["branch_calls"].get(key, {}))
    restored: PrioritizedReplay = saved["replay"]
    replay.__dict__.update(restored.__dict__)
    rng.setstate(saved["rng"])
    np_rng.bit_generator.state = saved["np_rng"]
    torch.set_rng_state(saved["torch_rng"])
    if saved.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
    print(f"Resumed {ctx.run_id} at {saved['state']['interactions']} interactions")
    return dict(saved["state"])


def describe(ctx: RunContext) -> str:
    return f"{ctx.method.name} seed={ctx.seed} tasks={','.join(t.replace('miniwob/', '') for t in ctx.train_tasks)}"


__all__ = ["RunContext", "execute_run", "load_trained_model", "describe", "ADAPTIVE_METHODS", "asdict"]
