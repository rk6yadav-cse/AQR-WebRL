"""Candidate-grounding audit, independent of any Q-network (plan section 4).

For every task (and perturbation) it measures what the candidate generator makes
possible before any learning happens:

- rule-based agent success: a lower bound on whether a successful action sequence is
  present in the candidate sets (instruction-grounding correctness);
- random valid-action success: task difficulty floor;
- candidate counts, empty-candidate states and no-op rates.

Run it before freezing a task suite: tasks where the rule-based agent fails need a
reason in ``docs/aqr_task_selection.md`` (e.g. unsupported scrolling) rather than
silent replacement after seeing model results.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path
from statistics import mean

import pandas as pd

from hvqqn.env.candidate_actions import generate_candidates, observation_signature
from hvqqn.training.rule_based import choose_action
from aqr_webrl.env.perturbations import PERTURBATIONS
from aqr_webrl.env.pool import EnvPool, suppress_known_env_warnings
from aqr_webrl.tasks import AUDIT_SEED_BASE, HELDOUT_TASKS, MAIN_TASKS, eval_instance_seed, max_steps_for


def audit_task(pool: EnvPool, task_id: str, perturbation: str, episodes: int, policy: str) -> dict:
    env = pool.get(task_id, perturbation)
    rng = random.Random(f"{task_id}:{perturbation}:{policy}")
    successes, counts, no_ops, empty, steps_list = [], [], [], 0, []
    for episode in range(episodes):
        observation, _ = env.reset(seed=eval_instance_seed(AUDIT_SEED_BASE, task_id, episode))
        reward, steps, episode_no_ops = 0.0, 0, 0
        for step in range(1, max_steps_for(task_id) + 1):
            if policy == "rule":
                action, candidates = choose_action(observation)
            else:
                candidates = generate_candidates(observation)
                action = rng.choice(candidates) if candidates else None
            counts.append(len(candidates))
            if action is None:
                empty += 1
                break
            before = observation_signature(observation)
            observation, reward, terminated, truncated, _ = env.step(action.to_env_action(env))
            steps = step
            if not (terminated or truncated) and before == observation_signature(observation):
                episode_no_ops += 1
            if terminated or truncated:
                break
        successes.append(float(reward > 0))
        no_ops.append(episode_no_ops / steps if steps else 0.0)
        steps_list.append(steps)
    return {
        "task_id": task_id,
        "perturbation": perturbation,
        "policy": policy,
        "episodes": episodes,
        "success_rate": mean(successes),
        "mean_steps": mean(steps_list),
        "mean_candidates": mean(counts) if counts else 0.0,
        "max_candidates": max(counts) if counts else 0,
        "empty_candidate_states": empty,
        "no_op_rate": mean(no_ops),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", nargs="+", default=list(MAIN_TASKS + HELDOUT_TASKS))
    parser.add_argument("--perturbations", nargs="+", default=["none"], choices=PERTURBATIONS)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("results/aqr/grounding_audit/audit.csv"))
    args = parser.parse_args()
    suppress_known_env_warnings()
    rows = []
    with EnvPool() as pool:
        for task_id in args.tasks:
            for perturbation in args.perturbations:
                for policy in ("rule", "random"):
                    row = audit_task(pool, task_id, perturbation, args.episodes, policy)
                    rows.append(row)
                    print(
                        f"{task_id:40s} {perturbation:15s} {policy:6s} success={row['success_rate']:.2f} "
                        f"candidates={row['mean_candidates']:.1f} (max {row['max_candidates']}) "
                        f"empty={row['empty_candidate_states']} no_op={row['no_op_rate']:.2f}",
                        flush=True,
                    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output, index=False)
    summary = frame.pivot_table(index=["task_id", "perturbation"], columns="policy", values="success_rate").reset_index()
    # Any success by either agent proves a successful action sequence exists in the
    # candidate sets; rule-based success additionally shows instruction grounding works.
    summary["solvable_in_candidate_space"] = (summary[["rule", "random"]].max(axis=1) > 0)
    summary.to_csv(args.output.with_name(args.output.stem + "_summary.csv"), index=False)
    print(summary.to_string(index=False))
    print(f"Audit written to {args.output}")


if __name__ == "__main__":
    main()
