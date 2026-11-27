"""Prioritized n-step replay with success-trajectory oversampling.

Changes from VQ-WebRL 1.0:

- stores encoded CPU tensors instead of raw observations (v1.0 pickled every
  screenshot, which made each recovery checkpoint ~2.4 GB);
- samples with numpy in O(N) per batch (v1.0 was O(N * B) in pure Python);
- returns importance-sampling weights w_i = (N * P(i))^(-beta) / max_j w_j for the
  actual mixture distribution (success oversampling + priorities), which v1.0 omitted.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aqr_webrl.env.encoding import EncodedState


@dataclass(frozen=True)
class Transition:
    state: EncodedState
    action_index: int
    reward: float  # n-step discounted (shaped) return
    next_state: EncodedState | None  # None when the bootstrap target is not needed
    discount: float  # gamma ** n for the bootstrap term
    done: bool
    success: bool
    task_id: str = ""


class PrioritizedReplay:
    def __init__(self, capacity: int, *, success_priority_boost: float = 2.0):
        self.capacity = int(capacity)
        self.success_priority_boost = float(success_priority_boost)
        self._items: list[Transition | None] = [None] * self.capacity
        self._priorities = np.zeros(self.capacity, dtype=np.float64)
        self._success = np.zeros(self.capacity, dtype=bool)
        self._position = 0
        self._size = 0
        self._max_priority = 1.0

    def __len__(self) -> int:
        return self._size

    def add(self, transition: Transition) -> None:
        priority = self._max_priority
        if transition.success:
            priority *= self.success_priority_boost
        index = self._position
        self._items[index] = transition
        self._priorities[index] = max(priority, 1e-6)
        self._success[index] = transition.success
        self._position = (self._position + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        alpha: float,
        beta: float,
        success_fraction: float,
    ) -> tuple[np.ndarray, list[Transition], np.ndarray]:
        size = self._size
        if size == 0:
            raise ValueError("Cannot sample from an empty replay buffer")
        scaled = self._priorities[:size] ** alpha if alpha > 0 else np.ones(size)
        p_all = scaled / scaled.sum()
        success_idx = np.flatnonzero(self._success[:size])
        n_success = int(round(batch_size * min(max(success_fraction, 0.0), 1.0))) if success_idx.size else 0
        n_uniform = batch_size - n_success
        chosen = []
        q = n_uniform / batch_size * p_all
        if n_success:
            p_success = scaled[success_idx] / scaled[success_idx].sum()
            chosen.append(rng.choice(success_idx, size=n_success, p=p_success))
            q = q.copy()
            q[success_idx] += n_success / batch_size * p_success
        if n_uniform:
            chosen.append(rng.choice(size, size=n_uniform, p=p_all))
        indices = np.concatenate(chosen)
        weights = (size * q[indices]) ** (-beta)
        weights = weights / weights.max()
        return indices, [self._items[i] for i in indices], weights.astype(np.float32)

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        priorities = np.maximum(np.asarray(priorities, dtype=np.float64), 1e-6)
        self._priorities[indices] = priorities
        self._max_priority = max(self._max_priority, float(priorities.max()))

    def recent_states(self, count: int) -> list[EncodedState]:
        """Distinct states of the most recently inserted transitions (newest first)."""
        states, seen = [], set()
        for offset in range(1, min(count, self._size) + 1):
            item = self._items[(self._position - offset) % self.capacity]
            if item is not None and id(item.state) not in seen and item.state.num_actions:
                seen.add(id(item.state))
                states.append(item.state)
        return states

    def success_count(self) -> int:
        return int(self._success[: self._size].sum())


def n_step_transitions(
    steps: list[tuple[EncodedState, int, float, bool]],
    final_next_state: EncodedState | None,
    *,
    gamma: float,
    n_step: int,
    success: bool,
    task_id: str,
) -> list[Transition]:
    """Build n-step transitions for one finished episode.

    ``steps[t] = (state_t, action_t, reward_t, done_t)``; the state after step t is
    ``steps[t + 1][0]`` or ``final_next_state`` for the last step (None if terminal or
    without candidates, in which case no bootstrap is used).
    """
    transitions = []
    count = len(steps)
    for start in range(count):
        reward = 0.0
        discount = 1.0
        done = False
        last = start
        for offset in range(n_step):
            index = start + offset
            if index >= count:
                break
            last = index
            reward += discount * steps[index][2]
            discount *= gamma
            done = steps[index][3]
            if done:
                break
        if done:
            next_state = None
        elif last + 1 < count:
            next_state = steps[last + 1][0]
        else:
            next_state = final_next_state
        transitions.append(
            Transition(
                state=steps[start][0],
                action_index=steps[start][1],
                reward=reward,
                next_state=next_state,
                discount=discount,
                done=done,
                success=success,
                task_id=task_id,
            )
        )
    return transitions
