from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from miniwob.action import ActionTypes

from hvqqn.env.candidate_actions import CandidateAction, generate_candidates, observation_signature
from hvqqn.env.grounding import EDITABLE_TAGS, SUBMIT_TOKENS, action_alignment_score, match_features, normalized_text, tokens
from hvqqn.env.miniwob_factory import make_miniwob_env
from hvqqn.results.dom_metrics import dom_state_hash, state_revisit_ratio
from hvqqn.tasks import DEFAULT_MAX_STEPS
from hvqqn.utils.io import append_jsonl


@dataclass(frozen=True)
class RuleEpisodeResult:
    task_id: str
    episode: int
    seed: int
    success: bool
    final_reward: float
    steps: int
    mean_candidates: float
    no_op_rate: float
    unique_dom_states: int
    state_revisit_ratio: float


def choose_action(observation: dict[str, Any]) -> tuple[CandidateAction | None, list[CandidateAction]]:
    candidates = generate_candidates(observation)
    if not candidates:
        return None, candidates
    fields_done = _fields_present_in_dom(observation)
    scored = [(_score_candidate(observation, candidate, fields_done), idx, candidate) for idx, candidate in enumerate(candidates)]
    scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    return scored[0][2], candidates


def run_episode(
    *,
    task_id: str,
    episode: int,
    seed: int,
    max_steps: int,
    render_mode: str,
) -> RuleEpisodeResult:
    env = make_miniwob_env(task_id, render_mode=render_mode)
    try:
        observation, info = env.reset(seed=seed)
        reward_value = 0.0
        steps = 0
        no_ops = 0
        candidate_counts: list[int] = []
        state_hashes = [dom_state_hash(observation)]
        for step in range(1, max_steps + 1):
            before_signature = observation_signature(observation)
            action, candidates = choose_action(observation)
            candidate_counts.append(len(candidates))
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
    finally:
        env.close()
    return RuleEpisodeResult(
        task_id=task_id,
        episode=episode,
        seed=seed,
        success=reward_value > 0.0,
        final_reward=reward_value,
        steps=steps,
        mean_candidates=mean(candidate_counts) if candidate_counts else 0.0,
        no_op_rate=no_ops / steps if steps else 0.0,
        unique_dom_states=len(set(state_hashes)),
        state_revisit_ratio=state_revisit_ratio(state_hashes),
    )


def run_task(
    *,
    task_id: str,
    episodes: int,
    base_seed: int,
    max_steps: int,
    render_mode: str,
    output_path: Path | None = None,
) -> list[RuleEpisodeResult]:
    results = []
    for episode in range(episodes):
        result = run_episode(
            task_id=task_id,
            episode=episode,
            seed=base_seed + episode,
            max_steps=max_steps,
            render_mode=render_mode,
        )
        results.append(result)
        if output_path:
            append_jsonl(output_path, result.__dict__)
    return results


def summarize(results: list[RuleEpisodeResult]) -> dict[str, float]:
    if not results:
        return {}
    return {
        "episodes": float(len(results)),
        "success_rate": mean(1.0 if result.success else 0.0 for result in results),
        "avg_steps": mean(result.steps for result in results),
        "avg_candidates": mean(result.mean_candidates for result in results),
        "avg_no_op_rate": mean(result.no_op_rate for result in results),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run deterministic instruction-grounding sanity checks.")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["miniwob/click-button-v1", "miniwob/enter-text-v1"],
    )
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=300000)
    parser.add_argument("--render-mode", choices=("headless", "human"), default="headless")
    parser.add_argument("--output-dir", type=Path, default=Path("results/rule_based"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    for offset, task_id in enumerate(args.tasks):
        max_steps = DEFAULT_MAX_STEPS.get(task_id, 10)
        output_path = args.output_dir / f"{task_id.replace('miniwob/', '').replace('-', '_')}.jsonl"
        results = run_task(
            task_id=task_id,
            episodes=args.episodes,
            base_seed=args.seed + offset * 1000,
            max_steps=max_steps,
            render_mode=args.render_mode,
            output_path=output_path,
        )
        summary = summarize(results)
        summary["elapsed_seconds"] = time.perf_counter() - started
        print(task_id, summary)


def _score_candidate(
    observation: dict[str, Any],
    candidate: CandidateAction,
    fields_done: bool,
) -> float:
    element = _element_by_ref(observation, candidate.ref)
    features = match_features(observation, candidate, element)
    score = action_alignment_score(observation, candidate, element)
    tag = candidate.tag.lower()
    cand_tokens = tokens(f"{candidate.text} {candidate.value}")
    needs_typing = _needs_typing(observation)

    if candidate.action_type is ActionTypes.FOCUS_ELEMENT_AND_TYPE_FIELD:
        if fields_done or not needs_typing:
            return -1.0
        editable_bonus = 2.0 if tag in EDITABLE_TAGS else 0.0
        value_bonus = 2.5 if candidate.field_value else 0.0
        return 4.0 + editable_bonus + value_bonus + score

    submit_like = bool(cand_tokens & SUBMIT_TOKENS) or tag == "input_submit"
    if needs_typing and fields_done and submit_like:
        return 5.0 + score
    if tag in {"input_checkbox", "input_radio"}:
        return 2.0 + 3.0 * features[6] + score
    if tag in {"option", "select"}:
        return 2.0 + 2.0 * max(features[0], features[1], features[6]) + score
    if needs_typing and submit_like and not fields_done:
        return 0.25 + score
    return 1.0 + 3.0 * max(features[0], features[1], features[2], features[4], features[6]) + score


def _needs_typing(observation: dict[str, Any]) -> bool:
    instruction_tokens = tokens(str(observation.get("utterance", "")))
    return bool(instruction_tokens & {"enter", "type", "fill", "write", "input"})


def _fields_present_in_dom(observation: dict[str, Any]) -> bool:
    values = [normalized_text(str(value)) for _, value in observation.get("fields", ())]
    values = [value for value in values if value]
    if not values:
        return False
    dom_values = " ".join(
        normalized_text(str(element.get("value", "")))
        for element in observation.get("dom_elements", ())
    )
    return all(value in dom_values for value in values)


def _element_by_ref(observation: dict[str, Any], ref: int) -> dict[str, Any] | None:
    for element in observation.get("dom_elements", ()):
        value = element.get("ref")
        if hasattr(value, "item"):
            value = value.item()
        if int(value or 0) == ref:
            return element
    return None


if __name__ == "__main__":
    main()
