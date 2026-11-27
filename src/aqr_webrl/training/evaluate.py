"""Greedy evaluation episodes with exact branch-call accounting.

Evaluation instances come from frozen seed ranges shared by every method and training
seed (``aqr_webrl.tasks``), so all comparisons are paired at the instance level.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from statistics import mean
from typing import Any

import torch

from hvqqn.env.candidate_actions import generate_candidates, observation_signature
from hvqqn.results.dom_metrics import dom_state_hash, state_revisit_ratio
from aqr_webrl.env.encoding import collate, encode_observation
from aqr_webrl.env.pool import EnvPool
from aqr_webrl.models.networks import AdaptiveResidualQNetwork, QNetwork
from aqr_webrl.models.segments import segment_rank
from aqr_webrl.tasks import eval_instance_seed


@dataclass(frozen=True)
class EvalRequest:
    task_id: str
    task_split: str  # "train" | "heldout"
    episodes: int
    seed_base: int
    max_steps: int
    condition: str  # checkpoint | final | gate_budget | noise | perturbation | shortlist_recall
    condition_value: str = ""
    perturbation: str = "none"
    checkpoint_step: int = 0


def branch_calls(model: QNetwork | None, phases: tuple[str, ...]) -> int:
    if model is None or model.branch is None:
        return 0
    return sum(model.branch.calls.get(phase, 0) for phase in phases)


@torch.no_grad()
def run_evaluation(
    request: EvalRequest,
    *,
    pool: EnvPool,
    model: QNetwork | None,
    device: torch.device,
    base_row: dict[str, Any],
    rng_seed: int,
    extra_row: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Run greedy episodes; ``model=None`` evaluates the random valid-action policy."""
    rng = random.Random(rng_seed)
    env = pool.get(request.task_id, request.perturbation)
    diagnose_shortlist = (
        request.condition == "shortlist_recall"
        and isinstance(model, AdaptiveResidualQNetwork)
        and model.gate_config.shortlist_k > 0
    )
    if model is not None:
        model.eval()
    rows: list[dict[str, Any]] = []
    recall_hits: list[float] = []
    agreement: list[float] = []
    for episode in range(request.episodes):
        instance_seed = eval_instance_seed(request.seed_base, request.task_id, episode)
        observation, _ = env.reset(seed=instance_seed)
        hashes = [dom_state_hash(observation)]
        reward_value, steps, no_ops, scored = 0.0, 0, 0, 0
        latencies: list[float] = []
        calls_before = branch_calls(model, ("eval",))
        for step in range(1, request.max_steps + 1):
            candidates = generate_candidates(observation)
            if not candidates:
                break
            before = observation_signature(observation)
            started = time.perf_counter()
            if model is None:
                index = rng.randrange(len(candidates))
            else:
                batch = collate([encode_observation(observation, candidates)], device)
                output = model(batch, rows=None, phase="eval")
                index = int(torch.argmax(output.q).item())
                if diagnose_shortlist:
                    hit, same = _shortlist_diagnostic(model, batch, index)
                    recall_hits.append(hit)
                    agreement.append(same)
            latencies.append((time.perf_counter() - started) * 1000.0)
            scored += len(candidates)
            observation, reward, terminated, truncated, _ = env.step(candidates[index].to_env_action(env))
            hashes.append(dom_state_hash(observation))
            reward_value = float(reward)
            steps = step
            if not (terminated or truncated) and before == observation_signature(observation):
                no_ops += 1
            if terminated or truncated:
                break
        calls = branch_calls(model, ("eval",)) - calls_before
        success = reward_value > 0.0
        rows.append(
            {
                **base_row,
                **(extra_row or {}),
                "task_id": request.task_id,
                "task_split": request.task_split,
                "evaluation_condition": request.condition,
                "condition_value": request.condition_value,
                "checkpoint_step": request.checkpoint_step,
                "evaluation_episode": episode,
                "instance_seed": instance_seed,
                "success": success,
                "reward": reward_value,
                "steps": steps,
                "censored_steps": steps if success else request.max_steps + 1,
                "no_op_rate": no_ops / steps if steps else 0.0,
                "unique_dom_states": len(set(hashes)),
                "state_revisit_ratio": state_revisit_ratio(hashes),
                "candidates_scored": scored,
                "branch_calls": calls,
                "quantum_usage_rate": calls / scored if scored else 0.0,
                "inference_latency_ms": mean(latencies) if latencies else 0.0,
            }
        )
    summary = {
        "success_rate": mean(float(row["success"]) for row in rows) if rows else 0.0,
        "mean_steps": mean(row["steps"] for row in rows) if rows else 0.0,
        "quantum_usage_rate": (
            sum(row["branch_calls"] for row in rows) / max(1, sum(row["candidates_scored"] for row in rows))
        ),
    }
    if diagnose_shortlist:
        summary["shortlist_recall"] = mean(recall_hits) if recall_hits else 0.0
        summary["shortlist_agreement"] = mean(agreement) if agreement else 0.0
        for row in rows:
            row["condition_value"] = (
                f"k={model.gate_config.shortlist_k};recall={summary['shortlist_recall']:.4f};"
                f"agreement={summary['shortlist_agreement']:.4f}"
            )
    return rows, summary


def _shortlist_diagnostic(model: AdaptiveResidualQNetwork, batch, chosen: int) -> tuple[float, float]:
    """Would full-candidate scoring pick an action inside the classical top-K?

    Diagnostic calls are counted under the ``diagnostic`` phase, never as cost.
    """
    k = model.gate_config.shortlist_k
    features = model.encoder(batch)
    classical = model.head(features)
    full = classical.clone()
    if model.gate is not None:
        margin = classical - classical.max()
        gate = model.gate(features, classical, margin)
        open_rows = (gate > model.eval_threshold).nonzero(as_tuple=False).squeeze(1)
    else:
        gate = torch.ones_like(classical)
        open_rows = torch.arange(classical.shape[0], device=classical.device)
    if open_rows.numel():
        full[open_rows] = full[open_rows] + gate[open_rows] * model.branch(features[open_rows], "diagnostic")
    best_full = int(torch.argmax(full).item())
    ranks = segment_rank(classical, batch)
    return float(ranks[best_full] < k), float(best_full == chosen)
