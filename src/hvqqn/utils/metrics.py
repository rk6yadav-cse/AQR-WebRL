from __future__ import annotations

from statistics import mean


def safe_mean(values: list[float]) -> float:
    return mean(values) if values else 0.0


def success_rate(rewards: list[float]) -> float:
    return safe_mean([1.0 if reward > 0.0 else 0.0 for reward in rewards])
