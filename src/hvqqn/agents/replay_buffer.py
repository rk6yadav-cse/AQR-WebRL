from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from hvqqn.env.candidate_actions import CandidateAction


@dataclass(frozen=True)
class Transition:
    observation: dict[str, Any]
    action: CandidateAction
    reward: float
    next_observation: dict[str, Any]
    done: bool
    bootstrap_discount: float = 1.0
    n_steps: int = 1
    success_trajectory: bool = False


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self._items: list[Transition] = []
        self._priorities: list[float] = []
        self._position = 0

    def add(self, transition: Transition, priority: float | None = None) -> None:
        value = float(priority if priority is not None else self.max_priority)
        if transition.success_trajectory:
            value = max(value, self.max_priority * 2.0)
        if len(self._items) < self.capacity:
            self._items.append(transition)
            self._priorities.append(max(value, 1e-6))
            return
        self._items[self._position] = transition
        self._priorities[self._position] = max(value, 1e-6)
        self._position = (self._position + 1) % self.capacity

    def sample(self, batch_size: int, rng: random.Random) -> list[Transition]:
        _, transitions = self.sample_with_indices(batch_size, rng)
        return transitions

    def sample_with_indices(
        self,
        batch_size: int,
        rng: random.Random,
        *,
        success_fraction: float = 0.0,
        priority_alpha: float = 0.0,
    ) -> tuple[list[int], list[Transition]]:
        if not self._items:
            return [], []
        size = min(batch_size, len(self._items))
        success_size = int(round(size * max(0.0, min(1.0, success_fraction))))
        success_indices = [
            idx
            for idx, transition in enumerate(self._items)
            if transition.success_trajectory
        ]
        selected: list[int] = []
        if success_size > 0 and success_indices:
            selected.extend(
                _weighted_sample_without_replacement(
                    success_indices,
                    self._priorities,
                    min(success_size, len(success_indices)),
                    rng,
                    priority_alpha,
                )
            )
        remaining = size - len(selected)
        if remaining > 0:
            pool = [idx for idx in range(len(self._items)) if idx not in set(selected)]
            selected.extend(
                _weighted_sample_without_replacement(
                    pool,
                    self._priorities,
                    min(remaining, len(pool)),
                    rng,
                    priority_alpha,
                )
            )
        return selected, [self._items[idx] for idx in selected]

    def update_priorities(self, indices: list[int], priorities: list[float]) -> None:
        for idx, priority in zip(indices, priorities):
            if 0 <= idx < len(self._priorities):
                self._priorities[idx] = max(float(priority), 1e-6)

    @property
    def max_priority(self) -> float:
        return max(self._priorities, default=1.0)

    def __len__(self) -> int:
        return len(self._items)


def _weighted_sample_without_replacement(
    indices: list[int],
    priorities: list[float],
    count: int,
    rng: random.Random,
    alpha: float,
) -> list[int]:
    if count <= 0 or not indices:
        return []
    available = list(indices)
    selected: list[int] = []
    for _ in range(min(count, len(available))):
        if alpha <= 0.0:
            choice = rng.randrange(len(available))
        else:
            weights = [max(priorities[idx], 1e-6) ** alpha for idx in available]
            total = sum(weights)
            threshold = rng.random() * total
            running = 0.0
            choice = len(available) - 1
            for idx, weight in enumerate(weights):
                running += weight
                if running >= threshold:
                    choice = idx
                    break
        selected.append(available.pop(choice))
    return selected
